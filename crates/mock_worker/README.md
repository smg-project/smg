# mock-worker

Multi-port mock HTTP/gRPC inference workers for scale-testing the SMG gateway's
routing and async-runtime behavior. One process hosts many protocol-accurate
stand-ins for vLLM/SGLang engines.

Two modes:

- **canned** (default) — every response is fixed (no model), in the shape of
  its route; a single optional `--gen-ms` delay. Cheap enough to run thousands
  of idle workers for measuring the gateway's own CPU/registration/routing cost.
- **realistic** (`--engine realistic`) — each worker runs a continuous-batching
  **engine simulator** that behaves like a real LLM engine on CPU, so the whole
  gateway (including load- and cache-aware routing) can be exercised without
  GPUs. See [Realistic engine](#realistic-engine).

## What it implements

**HTTP** (vLLM/SGLang HTTP surface the gateway probes and routes to):
- `GET /health` → `200 OK` (gates registration + health promotion)
- `GET /health_generate` → `200 OK`, as `/health` answers (the HTTP PD router
  checks each side of a pair with it)
- `GET /v1/models` → one model, `owned_by: sglang` (backend/model detection)
- `POST /v1/chat/completions` · `/v1/completions` · `/generate` — non-stream JSON
  or SSE (`data: {chunk}\n\n … data: [DONE]\n\n`; streamed `/v1/chat/completions`
  leads with one role chunk per choice carrying `delta: {"role": "assistant",
  "content": ""}`, `logprobs: null`, and `finish_reason: null`, emitted when the
  first engine output arrives — ahead of every engine output including an
  in-band `finish=error` or error-finished answer — and omitted only when a
  failure produces no output at all, namely a transport cut before any token or
  a closed engine channel, matching vLLM `v0.35.0`
  `chat_completion_stream_generator_raw` in
  `vllm/entrypoints/openai/chat_completion/serving.py`, lines 601–694 before
  `_raise_if_error` at 703 and `except GenerationError` at 977–980; no-output
  generator exceptions hit `except Exception` at 981–983); realistic and scripted
  `/generate` take a flat `input_ids` list of 32-bit IDs as their prompt ahead
  of `text` (falling back to `text` for any other non-batch `input_ids`; a
  batch of ID lists is never answered from a script: a realistic worker refuses
  it with 412 ahead of any script, a worker without an engine refuses it with
  412 taking nothing whenever an answer could be taken for it now from its own
  or `all` queue, its own or `all` marked answers, or keyed answers a request
  without an ask can take (a recorder's ask-named lines do not count), and
  answers canned otherwise, counting a miss if scripting was activated) and
  answer in the native shape (`text`, `output_ids`, `meta_info` — one object,
  or a JSON array for several scripted choices; streamed: one frame per token
  or `chunk_tokens` pieces with the cumulative `text` so far, `finish_reason:
  null`, and running `completion_tokens` capped at the final count, then a
  final frame carrying `output_ids: []` when the text frames carried the ids or
  all of the answer's `output_ids` otherwise, `finish_reason`, final counts,
  `e2e_latency` and any `matched_stop`, then `[DONE]`, with no separate usage
  chunk; several streamed choices carry top-level `index` and `meta_info.id`
  `<id>-<index>`); with
  `stream_options.include_usage: true`, chat and text completion streams (not
  realistic or scripted `/generate`, canned `/generate`'s native `meta_info`
  frame, or a prefill worker's prompt-side answer) append a final chunk with
  empty `choices` and `usage` before `[DONE]` (matching the
  non-streaming counts, including `prompt_tokens_details.cached_tokens` in
  realistic mode), and realistic responses carry the per-request `id` recorded
  by `GET /admin/requests`, carry one `x` per output token in non-streamed text
  (matching their streams and `/generate`; canned answers keep `mock`), and
  state the engine's `finish_reason` (`length` on
  the token limit, matching `/v1/messages`'s `max_tokens`; canned answers state
  `stop`); realistic and scripted answers read the request's token limit from
  the first of `max_completion_tokens`, `max_tokens`, `max_new_tokens` and
  `sampling_params.max_new_tokens` that holds a non-negative integer that fits
  in 32 bits (canned answers keep `--output-tokens`); following vLLM `v0.35.0`
  (`vllm/sampling_params.py:726-731`, `chat_completion/serving.py:363-383`,
  `completion/protocol.py:400,423`, `error_response.py:43-46`), `/v1/chat/completions`
  refuses a limit `<= 0` read from `max_completion_tokens` when it is a JSON
  integer at most `u32::MAX` and otherwise from `max_tokens` (the limit
  reader's fall-through, except that a negative `max_completion_tokens` is
  refused, as vLLM does, where the reader skips it) and `/v1/completions` refuses
  `max_tokens < 0` or `max_tokens == 0` unless `echo` is `true` (the mock does
  not echo the prompt: `echo: true` only lifts the refusal of a zero limit on
  `/v1/completions`; on a realistic or scripted answer whose read limit is 0 the
  text is empty where vLLM returns the prompt, whereas a canned answer keeps its
  fixed `"mock"` / `"x"` text and `--output-tokens` length because canned
  answers ignore the request's token limit for every limit) with HTTP 400
  `{"error": {"message": "max_tokens must be at least 1, got N.", "type": "BadRequestError", "param": "max_tokens", "code": 400}}`
  ahead of prefill, scripted, realistic, and canned handling (stated difference
  from SGLang `v0.5.21`: SGLang's chat route reads `0` as unset at
  `python/sglang/srt/entrypoints/openai/protocol.py:862-871,1132`, and its
  completions route refuses `max_tokens <= 0` even when `echo` is `true` at
  `protocol.py:416-421`; `/generate` and `/v1/messages` are unchanged; known
  limit: like the mock's limit reader everywhere, this check reads a limit only
  when it is a JSON integer, so any other JSON value is treated as unset and
  served with the worker's default length, whereas vLLM `v0.35.0` uses Pydantic
  v2 lax mode (`OpenAIBaseModel` in
  `vllm/entrypoints/serve/engine/protocol.py:37-39`, `chat_completion/protocol.py:271-276`,
  `completion/protocol.py:68`) and coerces integral floats, numeric strings,
  and booleans to an integer first — refusing `0.0`, `"0"`, and `false` as a
  zero limit at `vllm/sampling_params.py:726-731` — and refuses a non-integral
  float such as `1.5` via `validation_exception_handler` at
  `vllm/entrypoints/serve/exception_handling/handlers/validation.py:158-195`;
  the gateway refuses all of those non-integer values on its buffered, typed
  request path before a worker sees them, whereas a request body the gateway
  streams through unchanged (retries disabled, or a body above its buffer
  limit) reaches the worker as sent; also, because the mock's limit reader is
  route-blind — checking `max_completion_tokens`, `max_tokens`, `max_new_tokens`,
  and `sampling_params.max_new_tokens` on every route — a `/v1/completions`
  request carrying `max_completion_tokens: 0` passes the `max_tokens`-only
  validation check and is then answered with 0 tokens (`length`), whereas vLLM
  `v0.35.0`'s `CompletionRequest` (`vllm/entrypoints/openai/completion/protocol.py:68`,
  `completion/serving.py:243`) has no `max_completion_tokens` field and ignores
  it as an extra field; likewise, a `/v1/chat/completions` request whose limit
  the reader takes from `max_new_tokens: 0` (top-level or under
  `sampling_params`) passes validation and is answered with 0 tokens
  (`length`)), and scripted answers read
  the count of choices from `n` on `/v1/chat/completions` and `/v1/completions`
  and from `sampling_params.n` on `/generate` (0 counts as 1; canned and
  realistic answers always return one choice)
- `POST /v1/messages` — the same answers in the Messages shape: one JSON
  message, or the `message_start` … `message_stop` event stream (no `[DONE]`).
  On a realistic worker, ending a generation response early on any of the four
  routes — a client dropping a streamed body or disconnecting before a
  non-streamed answer, or an injected `after_tokens` failure cutting the answer
  — aborts the request on the engine at once under its engine id (including
  while the engine is paused), freeing its slot and KV references immediately
  and updating `/v1/loads` before the next pass. A request that finishes
  normally sends no abort. Known limits: engines that let an aborted running
  request run one more decode pass (such as SGLang's
  `Scheduler.abort_request`) or delay route-level aborts are not modeled.
- `GET /v1/loads?include=core` → `WorkerLoadResponse` (load-aware policies)
- `GET /model_info` · `/get_model_info` → the model path (the model id) and
  `is_generation: true`, which the gateway keeps as labels of the worker
- `POST /flush_cache` · `/start_profile` · `/stop_profile` — the gateway's admin
  fan-out: the flush clears the engine's cache (a canned worker has none) and
  answers 200; a profiling run starts with the body's options and ends with one
  trace file in its output directory (a run already in progress, or a stop with
  none, is a 409)

**gRPC** (one engine's scheduler service,
`--grpc-wire tokenspeed|vllm|sglang|trtllm`, TokenSpeed by default — the
gateway tokenizes, the worker speaks token ids):
`HealthCheck`, `GetModelInfo`, `GetServerInfo`, `Generate` (streamed chunks +
complete), `GetLoads`, `Abort` and `SubscribeKvEvents`. Both canned and realistic
workers accept `loads_only` subscriptions on all four wires. A canned worker
reports its open requests as rank zero, with any overrides from
`POST /admin/load/grpc:<port>`. It pushes a record at subscription, on changes
and on idle heartbeats. KV events require a realistic engine with prefix
caching and gRPC KV events enabled on TokenSpeed, vLLM or SGLang. On a
realistic worker across all four wires, dropping a `Generate` stream early (or
cutting it via `after_tokens`/`finish=error`) closes its event channels and
frees only that stream's engine submissions at once — including while paused,
without affecting another live stream with the same `request_id` or counting in
`GET /admin/ops/{worker}` `aborts` (explicit `Abort` RPCs alone). If the
simulated engine task exits before every choice finishes, `Generate` flushes
any choice that already completed and ends the stream with a single
`UNAVAILABLE` status carrying the Rust servicer's `"engine core reported fatal
failure"` message (`crates/engine_zmq_client/src/error.rs` `Error::EngineCoreDead`,
`crates/engine_zmq_adapter/src/client.rs` `zmq_status_of`), with no `Complete`
for any interrupted choice (the binary's graceful `SIGTERM` drains live streams
to completion rather than stopping the engine task). Known limits: engines that
finish one more step on an aborted running request (SGLang's
`Scheduler.abort_request`, TokenSpeed's next forward op) are not modeled, and
the Python vLLM servicer's `INTERNAL` status with vLLM `v0.35.0`'s
`EngineDeadError` message (`vllm/v1/engine/exceptions.py`, mapped by
`VllmEngineServicer.Generate` in `grpc_servicer/smg_grpc_servicer/vllm/servicer.py`
through `grpc_code_for` in `grpc_servicer/smg_grpc_servicer/vllm/errors.py`) is
not sent.

Only TokenSpeed reports resident tokens (`num_resident_tokens`) through
`GetLoads` and pushed records (a canned worker reports it only when stated). On
the vLLM gRPC wire, `GetLoads` and pushed load records populate
`active_token_usage` from the post-overlay `token_usage` when finite, in
`0.0..=1.0`, and consistent with running work (`token_usage > 0.0`, or
`token_usage == 0.0` with `num_running_reqs == 0` — reporting the realistic
engine's referenced-blocks ratio, `0.0` when idle with a warm prefix cache, and
`0.0` on an idle canned worker; outside `0.0..=1.0` it is left unset), unless
`POST /admin/load` states `active_token_usage` (including explicit `null`,
which leaves it unset). While the real vLLM servicer itself passes `Some(0.0)`
through when an engine's stats state `num_running_reqs > 0` with
`kv_cache_usage == 0.0`, the mock derives no value for that pair because its
canned worker has no block pool and would otherwise report `0.0` for as long as
it is busy; a test that wants that pair states `active_token_usage: 0` through
`POST /admin/load`. On the SGLang and TokenSpeed gRPC wires,
`active_token_usage` is reported only when `POST /admin/load` states it.

TokenSpeed, vLLM and SGLang support the admin fan-out's `FlushCache` (every
rank's cache cleared at once, `success: true`), `StartProfile` and `StopProfile`
(a run in progress refused with `success: false`, the trace file written at
the stop). `Embed` answers on the vLLM and SGLang wires with a vector fixed by
the input ids. `GetTokenizer` streams a recorded fetch or `--tokenizer-bundle`
(only production tokenizer files and `.tiktoken`/`.jinja`/`.model` suffixes),
and otherwise returns `unimplemented` along with LoRA RPCs. `--advertised-tokenizer-path`
overrides the path reported in `GetModelInfo` while keeping `--tokenizer` for
worker-local tokenization (the start refuses it with `--grpc-wire trtllm`, whose
`GetModelInfo` states no tokenizer path). The
TensorRT-LLM wire (`trtllm`) serves the engine's `TrtllmService`, which has no
admin fan-out RPCs: its `HealthCheck` answers the status `OK`, its server info
one width of each parallel kind, and its `Embed` answers `unimplemented`, as
the engine's does. Its `SubscribeKvEvents` streams the load records alone to
a `loads_only` subscription and answers `unimplemented` to an event
subscription: the engine relays no KV events on this wire. In a replay of a
recording made on another wire its model info states the recorded context
length, input bound and vocabulary size; a recorder on this wire keeps its
`GetTokenizer` fetch alone. A worker of that wire takes no role (the start
refuses `--worker-type` with it), and its requests carry no media and name no
rank.

The canned and scripted answers, the realistic engine and the data-parallel
ranks are the same behind each wire, and so are the prefill/decode roles but
on the TensorRT-LLM wire, which takes none. Each wire shapes its own
messages (a role is `disaggregation_mode` in the server args on the TokenSpeed
and SGLang wires, with `disaggregation_transfer_backend` mooncake, and
`kv_role` behind `kv_connector` MooncakeConnector on the vLLM one, whose info
is a struct of named fields the admin API's info patch sets by name: the mock
moves no KV cache and names Mooncake as its transport on every wire). On the
TokenSpeed wire a `shm_namespace_id`, `cache_trace_epochs`,
`peer_prefix_identity` or `peer_prefix_endpoints` the info patch states is
answered in the scheduler map of the server info too, and a
`constrained_decoding` text in the field of that name, spelled as the patch
spells it (`requested` and `always` are the policies a gateway accepts),
where the gateway reads them; each stays in the server args. Epochs or peer
endpoints stated as a text (`--server-arg <key>=<value>`, repeated for more,
and an entry of the library's `Config::server_args` always state one) enter
the scheduler map as a list where the text is a JSON array of strings
(`["epoch-a","epoch-b"]`), the kind the gateway reads; any other text stays a
text there, and the gateway makes no label of it. The
encode role (`--worker-type encode`) is the TokenSpeed, vLLM and SGLang
wires'. On each of them an admitted request's media count in the admin API's
`encode_references` by modality (`image`, `video`, `audio`), and
`--encode-ms-per-item <ms>` holds its answer that long for each media
reference it takes (default 0: no wait), so a bench of media processing
holds a known encode cost per item; a prefill on gRPC workers of the
TokenSpeed or SGLang wire with no ZMQ rank, given the same value, holds
its answer that long for each media item an encode worker encodes for the
request (each room of its encode
bootstrap info, each item an SGLang prepared control counts), as the
engine's prefill waits on their embeddings. On the
vLLM wire the worker advertises `ec_role` ec_producer behind `ec_connector`
ECCPUConnector (a prefill worker on that wire advertises the consumer side),
reads as vision-capable with a worker-side media processor (`mm_processor`
mock, so the gateway forwards media references to it), and answers every
`Generate` that carries `ec_transfer_params_json` with the encoder's token-less
completion, the media identity (the prompt ids as sent, one hash per media
item) and one pull handle per hash naming its own address. On the TokenSpeed
wire the worker mounts the engine's encoder service beside the scheduler's:
its `Encode` takes a request's one media item with its rendezvous room and a
request id (refused without, as the engine's adapter refuses them), runs the
realistic engine's admission hooks, counts in the admin API's `encodes` and
answers accepted; it reports health under the encoder service's name, as the
engine does in that role; its `Generate` is refused as the wrong pool, and a
prefill worker on that wire refuses a request whose `encode_bootstrap_info`
does not name a rendezvous for each media item once, and waits on each
media item's `bootstrap_room` on the encode worker's bootstrap port until the
encode worker completes it (or the prefill worker stops). A request reaches that
`Encode` only when the gateway processes the media itself, which it does for
a model whose family it has a media spec for, matched by a model id that
names the family (`llava` in it) or by the `model_type` in the model
directory's `config.json`: with the default model id and a text model's
tokenizer a chat request that carries an image is refused with
`multimodal_not_supported`. A model directory of a vision family serves it:
every worker is started with `--model mock-llava --tokenizer <dir>` and
registered with `<dir>` as its tokenizer path, which the gateway reads itself
(the mock serves no tokenizer of its own: where the gateway cannot read `<dir>`, the
model's requests are answered with `tokenizer_load_failed` once the load has
failed), and `<dir>` holds a `config.json` of the llava family (`model_type`,
`image_token_index`, the vision tower's `patch_size` and `image_size`),
tokenizer files with the token `<image>`, a `preprocessor_config.json` of a
CLIP image processor, and a chat template whose prompt holds one `<image>`
for each image: a template that walks the content parts renders an image
part as `<image>`, and one that prints the content as a string is given the
tag by the gateway. A prompt with another count of the tag (a walk of the
parts with no clause for an image part, a literal `<image>` in the text) is
refused with `multimodal_prompt_contract_mismatch`; with the right count the
request is answered, the encode worker takes one `Encode` for each image, and
a prefill and a decode worker take the request. That holds with the gateway's
Grand Central off and its media processing at `auto` or `router` (the
defaults are off and `auto`); with `--mm-processing worker` the gateway does
not process the media and refuses the request with `multimodal_not_supported`.
On the SGLang wire the encode worker serves the engine's encoder service on
the scheduler's port: `Encode` takes the media references of one modality
(`image` or `video` in any case; a part that names none is an image part) as
one part of a request's parts, under an index below their count (the engine
also holds that count to its bound of images; the mock holds no such bound),
with the host of its prefill worker, and counts in `encodes`; a prefill
worker handed
a prepared control answers its layout before any frame, and a decode worker
takes its prompt from that layout. A worker refuses the prepared request its
engine refuses: a prefill worker one that its control does not name as the
prefill side, that carries a layout, or whose control counts media and names
no single endpoint or carries an encode plan that is not whole (the
client crate's `validate_encode_plan`: per-encoder counts only beside an
endpoint list; such a list comes with counted media, at most one encoder an
item, no empty endpoint, a count list for each modality with items and no
other, each naming every encoder and summing to the modality's count, and an
item for every encoder); a decode worker one whose layout is missing,
names another request, or carries another version or binding than its
control; either one whose control or layout is larger than the byte bound of
the client crate's `Limits` (`RESOURCE_EXHAUSTED`, as the engine answers),
whose control carries no binding or a binding that is
not whole (the client crate's `validate_binding`: both request names, a
bootstrap with a host, a port and a room, the wire's layout contract, a
processor contract and a model revision), is of another version than the
wire's, or names a timeout of zero, one the client crate's
`validate_prepared_request` refuses (raw media or extra media, input
embeddings, a media identity, no sampling parameters or more than one
sequence asked, a LoRA name, hidden states asked), or a
layout with no control; a worker with no role every request with a prepared
control. A worker reads the control ahead of the request's media batches, as
the engine does: a request both refuse draws the refusal of its control. The
engine also holds the binding's contract names, the timeout's upper bound
and a bound on the media items to its own configuration: the mock has none
and reads none of them. The engine holds a decode worker's layout to the
client crate's `validate_manifest` (padded ids, the media items with their
spans, the placeholder token ids); the mock's prefill worker answers a
layout of the version, the binding and the prompt ids alone, and its decode
worker reads the request name, the version, the binding and the prompt ids
of a layout and no more. Ahead of the encode plan a prefill worker refuses a
control that counts media and names no single endpoint, also where the
control lists its encoders: the engine reads the single endpoint only where
no list stands, so the mock refuses that one split plan the engine serves.
What a gateway reads of such a worker at registration is set through the
admin API's info patch: the capability (the `sglang_prepared` server arg) and,
on the encode worker, the server args by which the engine's encoder says that
it processes media references itself (`mm_processor`, `mm_media_ref_schemes`).
On the TokenSpeed and the SGLang wires a
request's media items are checked against the shape the engine's adapter
requires before the canned answer: a known modality, the TokenSpeed item's
content hash and, on the prefill and regular roles, its encoder input (or the
encode room that hands the item over; a decode worker takes the gateway's
pixel-free clone, metadata alone), the SGLang batch's pixel tensor (or its
feature hash) and a video's placeholder token id, every tensor read as the
engine reads it (bytes matching the shape at the dtype's width; the SGLang
reader refuses a dtype outside its six, the TokenSpeed reader passes one it
does not know; on the TokenSpeed wire an inline payload through the adapter's
reader, an SHM handle with the servicer's checks: that byte length, a bare
name and, for the scheduler's feature, a dtype of bfloat16, float16 or float32,
the encoder reading its feature generically, a remote handle on a feature as
it came, pulled by the servicer, and a remote handle on a side tensor refused
as the servicer's generic reader refuses it), one SGLang batch per modality
(image or
video, an empty list reading as image) beside a primary batch, placeholder spans
inside the prompt and disjoint across the request's items, and, when the item
names its placeholder token id, spans that cover exactly the prompt's tokens of
that id; a wrong item is refused with `InvalidArgument` naming the item and the
field, so a gateway regression in a wire's items reads as a red row on the mock.
A regular worker takes a request with media once the gateway lets it through:
on every wire the gateway asks the model's family for a media spec (the model
directory above), and on the vLLM wire it also asks the workers, refusing the
request with `multimodal_not_supported` while every worker that would take the
pixels reports `supports_vision` false, as a regular worker of the mock does
unless `--supports-vision true` or the admin API's info patch says otherwise
before the gateway reads the model info. The realistic engine keys a media
item's tokens by the item. The gateway writes the same placeholder id under
every image, so the cache reads the ids under each placeholder span as one id
of the item's hash (below 2^30): on the vLLM wire the i-th entry of a batch's
`mm_hashes` over the batch's i-th span, on the TokenSpeed wire an item's
`content_hash` with its modality over the item's spans, on the SGLang wire one
value over all the spans of a batch (its `feature_hash`, or a fold of its
pixel tensor where the request carries none, taken where the cache reads the
request, so a prefill-role or scripted request does not pay for it: one batch
sent both ways reads as two items, and the mock cuts no batch into items by a
model family's grid). Where the wire names the item's placeholder id, a token
of another id under a span stays as sent; a token two spans claim goes to the
first of them, in the prompt's order, that takes its id. A vLLM request's
media is read one way, as the engine's servicer reads it: where a batch
carries tensors (`pixel_values` or `model_specific_tensors`), the batches with
tensors key their spans and a batch without them keys nothing; where none
does, as on the decode side of a pair that holds the language model alone,
every batch's hashes, in order, salt the whole prompt, folded with the first
token into that token's key (an empty prompt has no token to carry them). The
prompt's token count stays, a script and `--capture` read the ids as sent, the
same image is the same prompt to the cache, and another image parts the prompt
at the image's first token (`cached_tokens`, `GET /admin/truth`).
`--output-seed prompt` reads the prompt as the cache does: the same image
gives the same output, another image another. The KV
events follow each wire's engine. On the vLLM wire a stored block carries the
ids as sent and the item is in the block's hash alone, so an index built from
the events reads a prompt by its ids, two images under one placeholder id as
one prompt, as it does of the engine's events. On the SGLang and TokenSpeed
wires, whose engines write the item's id under its tokens themselves, the
events carry the keyed ids (read in the engines' servicers and clients, not
compared with an engine's events).
A reference batch on the SGLang wire (media URLs without a pixel tensor, the
form the gateway hands a worker that processes media itself) is the primary
batch's alone, travels with no extra batch, and is accepted as it stands: the
worker's processor or an encoder would resolve it, and the mock has neither.
`--capture` records the TokenSpeed wire's requests only. Beside the scheduler
service the server hosts the standard `grpc.health.v1` service (`Check`,
`Watch`): the known service names are SERVING exactly when `HealthCheck`
answers healthy (`POST /admin/serving/{port}` flips both), and any other name
is unknown (`NOT_FOUND` on `Check`, `SERVICE_UNKNOWN` on an open `Watch`
stream); the gateway detects a worker's runtime by the scheduler service that
answers its health check, so a worker serves one. Known `grpc.health.v1`
service names by wire and `--worker-type` role are: vLLM (all roles) `""` and
`vllm.grpc.engine.VllmEngine`; SGLang (non-encode roles) `""` and
`sglang.grpc.scheduler.SglangScheduler`, and SGLang `--worker-type encode`
`""`, `sglang.grpc.scheduler.SglangScheduler`, and
`sglang.grpc.encoder.SglangEncoder` (matching `engine_servicer`'s SGLang
encoder); TokenSpeed (non-encode roles) `""` and
`tokenspeed.grpc.scheduler.TokenSpeedScheduler`, and TokenSpeed
`--worker-type encode` `""` and `tokenspeed.grpc.encoder.TokenSpeedEncoder`;
TRT-LLM (all roles) `""` and `trtllm.TrtllmService`. Each listening worker port
generates a fresh 32-hex-character `smg-instance-id` metadata value when its
server starts (matching `engine_servicer`'s `HealthReporter::new`, so distinct
ports in one process carry distinct ids and restarting a port reports a new id)
and attaches it to `Check` responses for known services and to `Watch`
responses for both known and unknown services — never on `Check`'s `NOT_FOUND`
error (the Python servicers in `grpc_servicer` send no `smg-instance-id`).

A request's adapter selector (`lora_id`) on the SGLang wire is held to the
adapters the worker's server args state, by the two entries the engine reads
from its own: where they hold a boolean `enable_lora` (the admin API's info
patch, `/admin/info/{port}`, states one), `false` refuses every selector and
`true` passes the `lora_name` or the `lora_id` of an entry of `lora_paths`
and refuses every other, `INVALID_ARGUMENT` with the engine's text behind the
mock's `mock-worker: ` prefix, ahead of the request's media batches. A worker
that states no `enable_lora` serves every selector, where an engine with no
adapters refuses them all; no answer differs by its adapter.

A request that asks hidden states (`return_hidden_states`) on the SGLang wire
is held to the cap the worker's server args state, by the two entries the
engine reads from its own launch (the admin API's info patch,
`/admin/info/{port}`, states them): a `return_hidden_states_mode` of `last`
refuses the ask, `full` or a true `enable_return_hidden_states` passes it, and
any other stated value refuses it, `INVALID_ARGUMENT` with the engine's text
behind the mock's `mock-worker: ` prefix, ahead of the request's media
batches. The flag is true as a boolean `true` and as the string `true` or `1`
in any case; any other string is false. A worker that states neither entry
passes the ask, as an engine without the cap does; no answer of the mock
carries hidden states.

**ZMQ** (`--zmq-handshake <ipc://…> --zmq-count N [--zmq-start-index I] [--zmq-wire vllm|tokenspeed|sglang]`):
mock `EngineCore` ranks on the `engine-zmq-client` wire (`--zmq-wire vllm` by
default, speaking vLLM's `EngineCoreRequest`/`EngineCoreOutputs`;
`--zmq-wire tokenspeed`, speaking TokenSpeed `v0.1.1`'s msgpack wire; or
`--zmq-wire sglang`, speaking the SGLang `v0.5.21` msgpack plugin wire). Unlike
the HTTP and gRPC workers, which bind and are dialed, each rank dials the
frontend's handshake address, registers, takes requests and pushes output
batches; the admin API sees it as worker `zmq:<index>`.

On `--zmq-wire tokenspeed`, each rank serves whole-request traffic in either
canned mode (default) or `--engine realistic` mode following TokenSpeed
`v0.1.1` (`zmq_msgpack.py` / `zmq_wire.py` / `io_struct.py`): it dials with
its 2-byte little-endian `engine_index` (`HELLO` without `engine_count`,
`READY`, then `EngineCoreReadyResponse` with `vllm_version = "tokenspeed-0.1.1"`,
`dtype = bfloat16`, empty `positional_layouts` and `request_types`, and
`block_size` — the shared struct key that `engine-zmq-client` aliases with
`prefix_granularity`), decodes `0x00` `TokenizedGenerateReqInput` and `0x01`
`Abort` (`list[str]`), drops `0x02`/`0x03` and malformed frames, and emits
base 14-slot `BatchTokenIDOutSlim` messages with cumulative `completion_tokens`
and empty logprob lists. A frontend `Abort` cancels the request silently with
no output frame (and aborts it in the realistic engine so its running/waiting
slot is freed); `GET /admin/zmq/zmq:<index>` tracks pushed batch messages and
output rows, and `POST /admin/zmq/zmq:<index>/engine-dead` sends
`ENGINE_CORE_DEAD` and stops the rank.

In canned mode, each rank emits one row per message with a separate trailing
empty `"stop"` row (or `"abort"` for `n != 1` or an `Add` after shutdown),
`cached_tokens = 0`, and follows the canned vLLM rank rule (no stats until
stated) by sending `kv_total_pages = 0` (along with zero running, waiting, and
active-page counts) so `TokenSpeedProtocol::decode_batch` reports no load
(`None`).

In `--engine realistic` mode, each rank runs a mock `Engine` for real
prefill/decode timing, prefix caching (`cached_tokens`), and `--max-running`
admission/queueing, and emits **at most one `BatchTokenIDOutSlim` message per
scheduler pass**, with a row for each live request that has a token or a finish
in that pass; a pass in which no live request has either (such as a prefill pass
that does not finish its prompt) sends no message. Following TokenSpeed
`v0.1.1` (`generation_output_processor.py:1252-1277, 1314-1324`), a finishing
request's final token and finish reason travel together in one row (and
`max_new_tokens = 0` emits one empty-id row with `"length"`). The only finish
reasons it can emit are `"length"` (from the mock `Engine` on reaching
`max_new_tokens`) and wire-level `"abort"` (for `n != 1` or an `Add` after
shutdown); `"stop"` (no EOS/stop-token/grammar check) and `"error"` (no model
execution or injected fail fault) cannot occur on this path. The engine does
not register with the admin fault fleet, so `/admin/fault/{worker}/…`,
`/admin/load/{worker}`, `/admin/script/{worker}`, `/admin/reset/{worker}`,
`/admin/cache/{worker}`, and `POST /admin/truth/{worker}` answer `404` for
`zmq:<index>`, and `GET /admin/fleet` answers `200` and leaves `zmq:<index>`
out. It still participates in the process-wide arrival-time oracle
(`GET /admin/requests`, `GET /admin/truth`) until the rank exits
(`retire_from_oracle`), and fleet-wide `POST /admin/reset` clears these ranks'
prefix caches as well. When `kv_capacity_tokens > 0`, each pass message carries
the exact four-field pre-retirement load snapshot captured once per
`Engine::step_pass` after that pass's admissions and preemptions and before
finished requests release their active blocks (matching TokenSpeed `v0.1.1`
`event_loop.py` / `load_snapshot.py` / `zmq_msgpack.py`, read in source, so the
client's `stats_count_finishing` reconciles all simultaneous finishes in the
pass to idle): `kv_total_pages` is `params.capacity_blocks()` (matching the
handshake's `num_gpu_blocks`), `num_running` is the pass's running count
including finishing requests, `num_waiting` is the post-admission waiting queue
count, and `kv_active_pages` is the deduplicated referenced block count
(clamped to `kv_total_pages`). That per-pass batch and snapshot travel together
as one item through `--request-overhead-ms` delivery delays and output
backpressure without drifting into a later pass; a wire-level refused `Add`
(`n != 1` or after shutdown), which never enters `Engine`, reports the engine's
current post-step snapshot. When `kv_capacity_tokens == 0`, all four load
fields stay `0` (`load: None`).

In both modes, `return_logprob` and sampling fields beyond `max_new_tokens`
and `n != 1` are ignored, and parse-time validation refuses `--zmq-lockstep`
(TokenSpeed has no lockstep waves), `--zmq-step-ms`, `--zmq-add-delay-ms`,
`--worker-type` (`prefill`, `decode`, `encode`), `--script`, and
`--kv-events-zmq-base-port` on `--zmq-wire tokenspeed`.

On `--zmq-wire sglang`, each rank serves whole-request traffic in either canned
(default) or `--engine realistic` mode following
the SGLang `v0.5.21` msgpack plugin (`zmq_plugin.py` / `zmq_msgpack.py` over
SGLang `io_struct.py` and `scheduler.py`): it dials with its 2-byte
little-endian `engine_index`, sends `HELLO`/`READY` with
`engine_count = max(1, --zmq-count)`, and registers `EngineCoreReadyResponse`
with `vllm_version = "sglang-0.5.21"`, `dtype = bfloat16`,
`tensor_aux_frames = true`, and `positional_layouts` declaring all six SGLang
`v0.5.21` positional structs (`TokenizedGenerateReqInput`,
`TokenizedEmbeddingReqInput`, `EncoderDispatchErrorReq`, `SamplingParams`,
`MultimodalProcessorOutput`, `MultimodalDataItem`). It decodes `0x00`
`TokenizedGenerateReqInput` (accepting and ignoring trailing aux tensor and
`RequestMeta` frames, and answering `n != 1`, empty `input_ids`, embedding
requests, or readable-rid malformed `Add` frames with a terminal `"abort"` row
carrying `finished_status = [400]` and `prompt_tokens = [0]` matching
`zmq_msgpack.py::MsgpackSendSocket.send_terminal_abort`; an
`EncoderDispatchErrorReq` fails only a matching live request sent with
`need_wait_for_mm_inputs == Some(true)` and emits one terminal `"abort"` row
carrying its `error_msg` (`"Aborted"` if empty),
`finished_status = [Some(error_code)]`, the live request's `prompt_tokens`, and
`completion_tokens = [0]` while ignoring inactive or non-waiting ids, matching
SGLang `receiver.py:2315-2331, 2358` / `request_receiver.py:240-249` — unlike
the real engine, which removes a request from `waiting_by_rid` once its encoder
inputs arrive, the mock has no embedding-arrival moment so a flagged
request stays eligible to be failed for as long as it is live), `0x01` `Abort`
(`list[str]`, matched by prefix `rid.starts_with(prefix)` as SGLang's scheduler
does, cancelling every matched live request and pushing a terminal `"abort"` row
with `finished_status = [None]`), and `0x02` `Control` (`[call_id, method,
args]`: `flush_cache` follows `SchedulerFlushWrapper` (`flush_wrapper.py:41-65`),
answering `ControlReplySlim(success = true)` when idle — and clearing the
engine's prefix cache in `--engine realistic` mode — failing immediately with
the scheduler's pending-request message when `timeout_s <= 0` and requests are
live, waiting until idle or `timeout_s` expiry when `timeout_s > 0` (idle is
checked first, so a flush that is already idle at check time succeeds even if
the deadline passed, matching `flush_wrapper.py:47-55`), and refusing a
concurrent second flush while one is waiting; profiler calls and unknown methods
answer `success = false`). In canned mode, each
generated token emits one 24-slot `BatchTokenIDSlimOutput` row, with the final
token's row carrying the finish reason (`"length"` when the request's
`max_new_tokens` ends generation, `"stop"` when `max_new_tokens` is omitted and
`--output-tokens` ends it; `max_new_tokens = 0` emits one empty-id row with the
reason, and an `Add` after shutdown emits `"abort"` with `prompt_tokens = [0]`),
cumulative
`completion_tokens`, `cached_tokens = 0`, and `kv_total_tokens = 0` (along with
zero running, waiting, and used-token counts) so `SglangProtocol::decode_batch`
reports no load (`None`). In `--engine realistic` mode, each rank runs its own
oracle-only `Engine` via `Config::engine_for` (attaching the local tokenizer's
output table when configured, plus `--max-running`, `--max-batched-tokens`,
`--kv-tokens`/`--kv-blocks`, prefix cache, timing model, and
`--request-overhead-ms`), partitions its prefix cache by `cache_salt`,
`extra_key`, and `lora_id` (matching SGLang `v0.5.21` `Req.__init__` and
`RadixKey`: empty `cache_salt` normalizes to absent, while empty `extra_key` or
`lora_id` stays a distinct partition from absent, `lora_id` appends onto
`extra_key`, and `(extra_key, cache_salt)` stay distinct; the gateway adapter
strips empty strings before they reach this wire, so only a direct wire client
can send one), emits
at most one multi-row `BatchTokenIDSlimOutput` per scheduler pass (joining each
finishing request's final token and `"length"`/`"stop"` reason into one row,
skipping empty passes, reporting the engine's `cached_tokens`), and attaches
the four token-unit load-tail fields (`num_running`, `num_waiting`,
`kv_used_tokens` = active non-evictable tokens of blocks held by running
requests excluding idle cached blocks, clamped once in token units to
`kv_total_tokens`, `kv_total_tokens` = token capacity, or
all zeros when KV capacity is `0`), captured per pass before finished requests
retire and cached for 50 ms matching `zmq_msgpack.py::LOAD_TAIL_REFRESH_S`;
idle `flush_cache` enqueues the engine prefix-cache reset asynchronously in a
FIFO queue inside the rank's select loop so back-to-back idle flushes both
succeed in order while input and `engine-dead` stay live (a concurrent second
flush is refused only while another flush is waiting for idle). When every
remaining live request has already finished in the engine and is only waiting
out `--request-overhead-ms` delivery, an immediate busy `flush_cache`
(`timeout_s <= 0`) still refuses until delivery finishes and reports
`#queue-req: 0, #running-req: 0`. On
`engine-dead` or premature engine exit
the rank releases its leases, aborts live requests, retires from the arrival
oracle, drops any delayed overhead batches or pending `flush_cache`, and emits
`ENGINE_CORE_DEAD`. Realistic SGLang
ranks are not registered in the fault fleet (`/admin/fault/zmq:<index>/*`
returns `404`), and the three live-engine unknowns (whether a running abort
carries a final token, exact 50 ms refresh timing / idle `HealthCheckOutput`,
and `kv_events_config` in `ready_response`) keep the same mock choices in
realistic mode as in canned mode. `GET /admin/zmq/zmq:<index>` tracks pushed
request-batch message and output counts (control replies are not counted, as on
vLLM), and `POST /admin/zmq/zmq:<index>/engine-dead` sends
`ENGINE_CORE_DEAD` and stops the rank (dropping any pending `flush_cache`).
Parse-time validation refuses a last rank index (`--zmq-start-index` +
`--zmq-count` - 1) above `u16::MAX`, `--zmq-lockstep` (SGLang has no lockstep waves),
`--zmq-step-ms`, `--zmq-add-delay-ms`, `--worker-type` (`prefill`, `decode`,
`encode`), `--script`, and `--kv-events-zmq-base-port` on `--zmq-wire sglang`
(plus `--max-running 0` and `--max-batched-tokens 0` under `--engine realistic`).

On the default `--zmq-wire vllm` wire, each rank takes `EngineCoreRequest`s and
pushes `EngineCoreOutputs` with the engine's load as `scheduler_stats`. In its
handshake ready response, each rank states its own engine limits (`max_model_len`
from `--context-length`,
`max_num_seqs` from `--max-running`, `block_size` from `--block-size`,
`max_num_batched_tokens` from `--max-batched-tokens`, `kv_cache_size_tokens`
from `--kv-tokens`/`--kv-blocks` after `--worker-kv-tokens`, and
`num_gpu_blocks` from the engine's block pool, or `0` when KV capacity is `0`),
in both canned and realistic modes. In realistic mode, the first output of each
request served by the engine carries `prefill_stats` (`num_prompt_tokens`,
`num_cached_tokens`, and `num_computed_tokens` as the uncached prompt tokens),
except that a terminal output with no preceding token that ends with `Abort` or
`Error` omits `prefill_stats` (matching vLLM's engine core); subsequent outputs
omit it, and a canned rank sends none outside a scripted answer. A scripted
answer reports `prefill_stats` on its first output by the same rule:
`num_prompt_tokens` from `"prompt_tokens"` or the request prompt,
`num_cached_tokens` from `"cached_tokens"`, and `num_computed_tokens` as the
saturating difference, and omits `prefill_stats` when it has no output tokens
and finishes with `abort` or `error`. A realistic ZMQ rank (including a prefill
rank under `--prefill-engine true`) keys its prefix cache by the request's
`cache_salt` as opaque bytes, by its adapter's name (`lora_request`) and by its
media (`mm_features`, typed or raw), and stamps the salt on stored KV events;
no salt and an empty salt share the unsalted cache, and
`POST /admin/truth/{worker}` queries the unsalted cache with no adapter and no
media. Every ZMQ rank, including a canned rank, a scripted request, and a
prefill rank under `--prefill-engine false`, rejects an `Add` whose raw
`mm_features` is malformed with a `validation_error` before serving it.
`--zmq-step-ms <ms>` has the ranks send an engine's steps: one message per
period carrying the next token of every running request (a request that
produced faster than the period waits its turn, one output per step), instead
of one message per token;
`GET /admin/zmq/zmq:<index>` reads what the rank pushed since it connected,
the messages that carried request outputs and the outputs in them
(cumulative; a reset does not clear them). A frontend `Abort` frame cancels
each live request's forwarder, drops its outputs still waiting under
`--zmq-step-ms`, ends it in a canned rank's open-request count, and — for a
non-scripted realistic request — aborts it on the simulated engine at once
(including while paused, or stopping submission during `--zmq-add-delay-ms`).
Matching vLLM's `EngineCore.abort_requests`, a frontend abort publishes no
`Abort` output and no `finished_requests` entry on the wire (and ignores
unknown, already-finished, and repeated ids); a terminal that left before the
abort stays the only one. Engine-decided aborts (an `Add` refused during
shutdown, or an internal `Engine::abort`) still publish one `Abort` terminal
output. Scheduler-driven terminal batches (normal finishes on realistic, canned,
and prefill short-circuit ranks, `after_tokens` / `finish=error` cuts on a
realistic rank, and scripted answers ending with `stop`,
`length`, or `error`) carry `EngineCoreOutputs.finished_requests` only when the
startup handshake named a `coordinator_output` without
`data_parallel_external_lb: true`, matching vLLM's `include_finished_set` rule
(so this repository's default frontend handshake omits the field).
Engine-decided finishes outside a scheduler step (an `Add` refused while
stopping, a script error on `Add`, a malformed raw `mm_features` validation
error on `Add`, a pre-engine `fail` status fault including a prefill rank's
status fault with `after_tokens`, an internal `Engine::abort`, or a scripted
`abort`) always carry `finished_requests`, matching vLLM's
`_send_finish_outputs_to_client`. A realistic ZMQ rank honors
`POST /admin/fault/zmq:<index>/fail` for unscripted requests (see [Fault
hooks](#fault-hooks)): `stall_ms` holds the request without blocking other
requests and is cancelled silently by a frontend `Abort` or `engine-dead`,
moving neither `failed_total` nor `cut_total` (`stalled_total` counts when the
fault is taken; `failed_total` and `cut_total` move only when the rank's output
writer pushes the terminal batch, including under `--zmq-step-ms`); on regular
and decode ranks, a status without `after_tokens`
skips the engine and sends one empty `Error` batch carrying `finished_requests`,
while `after_tokens=K` and `finish=error` lower the request's engine token limit
to `K + 1` when it asks for more, so the engine runs it for `K + 1` tokens and
ends it at that limit (never computing or caching beyond token `K + 1`), while
the wire forwards `K` tokens and replaces the finish with one empty `Error`
terminal carrying `finished_requests` under `include_finished_set` (both give
the same wire frames). On a realistic prefill rank, any status fault without
`finish=error` (with or without `after_tokens`) skips the engine on both
`--prefill-engine false` and `--prefill-engine true`, sends one empty `Error`
batch carrying `finished_requests`, and counts under `failed_total` without
`after_tokens` or `cut_total` with `after_tokens`; `finish=error` wins over a
status, counts under `cut_total`, and sends one empty `Error` batch whose
`finished_requests` follows `include_finished_set` (without the engine under
`--prefill-engine false`, and after the engine's zero-token prefill under
`--prefill-engine true`, where an internal `Engine::abort` stays `Abort` without
counting `cut_total`). Adding `error_code=C` (with optional `error_message=MSG`,
default `"injected"`, and `error_retryable=true|false`, default `false`) attaches
vLLM's `RequestError` map (`{"code", "message", "retryable"}`) to that `Error`
terminal output alone (never to token outputs, `Stop`, `Length`, or `Abort`;
omitting `error_code` leaves `error` unset as before): a pre-engine status fault
produces the pre-scheduler shape (`finished_requests` always set, no events or
stats, matching vLLM's `validation_error` and `engine_paused` pre-scheduler
refusals), while `finish=error`, and `after_tokens=K` on regular and decode
ranks, produce the scheduler-step shape (`finished_requests` under
`include_finished_set`, with the known difference from vLLM's async
grammar-compile refusal that, except under `--prefill-engine false`, the mock's
request was scheduled on the engine — carrying a `Scheduled` event and running
`K + 1` tokens on regular/decode ranks — rather than failing before scheduling). `POST /admin/zmq/zmq:<index>/engine-dead` (on either a realistic
or a canned rank; a single rank name, not `all`) stops that rank from taking
new requests, aborts its in-flight work with no per-request output, sends one
raw 16-byte `ENGINE_CORE_DEAD` frame on its output socket after any batches
already handed over, keeps the output socket open briefly before closing the
input socket, leaves its lockstep group, stops its KV publisher, and ends that
rank's task (other ranks, workers and the admin API keep serving; when it was
the process's last worker, the process exits with status 1, as for any last
worker that stops). The route knows a rank once it starts dialing the frontend
(after binding its local sockets): called before the rank has connected, it
answers `200`, the rank still completes its handshake when a frontend binds,
and then sends the frame as its first message and ends (`GET /admin/zmq/{worker}`
still answers `404` for that rank until it has connected). A lockstep rank
reserves its group seat synchronously when `zmq::serve`, `zmq::serve_until`, or
`zmq::serve_until_with_kv` is called (dropping the returned future before
writer handoff — including before its first poll — releases the seat; once
connected, the rank's output writer holds the seat until it ends), and the
`mock-worker` binary builds every rank's future in the cohort via
`zmq::cohort_until` before spawning any (sharing one private lockstep group
that is never placed in the per-address registry used by `zmq::serve*`), so a
rank that exits early (for example on a bind failure or a pre-armed
`engine-dead`) never strands a sibling that has not been polled yet, and a
cohort never interferes with individually constructed ranks at the same
address. A library caller that builds its ranks one at a time with
`zmq::serve*` and constructs a rank's future only after another of those
ranks has already left still gets a group of its own that waits for
`--zmq-count` members, and its seat in the others' group stays empty, so
neither the late rank nor its surviving siblings complete a lockstep step. Each
surviving rank still declares `--zmq-count` in its `HELLO`, so a frontend that
takes the count from `HELLO` still waits for the failed rank, and so does a
frontend given `--zmq-count` itself (the gateway's `dp_size`); only one told to
expect the survivors' count is served. While a lockstep rank is accepting input,
only a `StartDpWave` from the frontend arms its step timer (after its input
closes on stop or disconnect, a parked rank with queued output arms its own step
to drain it); if a delayed add (`--zmq-add-delay-ms`) lands after its group has
parked and is still live, the rank requests a new wave via `StartWave`
(`DpControlMessage::StartWave(wave)`), at most once per parked wave, so a delay
beyond the frontend connector's re-wake budget still wakes the whole group. In
`GET /admin/zmq/{worker}`, `wakes` counts each transition out of the parked
state — a `StartDpWave` obeyed while parked, or the self-armed drain start after
input closes (a wave start obeyed while the rank is already running raises
`wave` without incrementing `wakes`, so `parks == wakes` whenever the rank is
parked, both before and after a stop). Lockstep `StartWave` limits relative to vLLM: (1) `POST
/admin/fault/{worker}/pause` does not suppress `StartWave` (a delayed add on a
paused lockstep rank behaves like an add without delay, whereas vLLM sends no
`start_wave` while its scheduler is paused); (2) the mock sends `StartWave` only
when the group has parked since the add was read, leaving the initial wake to
the frontend (vLLM `v0.35.0` sends `start_wave` for every add that lands while
its engines are not running); (3) the mock does not emit vLLM's rank-0
idle-to-running `start_wave` mirror, because the gateway's connector answers
every `StartWave` from an engine with another `StartDpWave` broadcast; and (4)
the rank that sends `StartWave` does not start itself — it waits for the
frontend's `StartDpWave`, so the frontend must not exclude it (matching the
gateway's connector, whereas vLLM sets `engines_running = True` on the
requester and its coordinator rebroadcasts with `exclude_engine_index`).
A realistic ZMQ rank executes the `reset_prefix_cache` utility call
(`[reset_running_requests, reset_connector]`, up to two optional positional
arguments read by Python truthiness of the decoded msgpack value, defaulting to
`false`; more than two arguments fail the call, and other utility methods fail
as unknown) synchronously on its engine between passes (including while paused)
without blocking the rank's read loop: when `reset_running_requests` is false
and any block is in use, it answers `false` without changing the cache, running
requests, snapshot, or KV events; otherwise it preempts running requests LIFO
when `reset_running_requests` is true, clears the local prefix cache and cache
mirror (leaving waiting requests queued, `--global-l3-blocks` intact, and any
pending `POST /admin/reset` untouched), hands `AllBlocksCleared` to the
KV-event publisher at once (matching vLLM with the gateway's flush hook, where
plain vLLM queues `AllBlocksCleared` until its next step), and answers `true`.
In-flight utility replies flush before a graceful exit (the writer waits until
every output sender closes), and no utility reply follows `ENGINE_CORE_DEAD` on
`engine-dead` (the writer stops reading outputs at the dead frame).
Known limits: `POST /admin/fault/{worker}/pause` queues new requests (vLLM's
`keep` mode) and never refuses them with `engine_paused` (use `fail` with
`status=503&error_code=engine_paused&error_retryable=true` to emit that cause), canned ZMQ ranks have no prefix cache and always answer `true` to
valid `reset_prefix_cache` calls, utility calls arriving during graceful drain
are still answered rather than rejected with `"Server shutting down"` (matching
vLLM's `_reject_utility_in_shutdown` is deferred), `reset_connector` is
accepted as a no-op with no external KV connector or deferred-free refusal
modeled, and a forced reset with a `mamba` group omits the free-time decode
store before `AllBlocksCleared` as `POST /admin/reset` does. A rank waits for the frontend to
bind its handshake endpoint in three rounds of 30 s, each round it misses
logged (a gateway binds the handshake of a worker it was started with at that
worker's first health probe, up to one check interval after its own start),
then gives up.

In realistic mode, each request served by the engine also carries per-request
scheduling events (`EngineCoreOutput.events`): `Queued` at arrival and
`Scheduled` at the start of its admitting pass ride on its first output (its
first token, or its terminal output when it produced no token), and each
preemption adds its `Preempted` and the re-admitting `Scheduled` to the next
output (to the first one when preempted before its first token); other outputs
and an aborted request's terminal output omit `events`. Every
`RequestBatchOutputs` a rank sends carries its outgoing time (`timestamp`) in
non-negative seconds on one monotonic clock per rank shared with those events
(shifted by `--request-overhead-ms` on engine deliveries so `timestamp -
Scheduled` reflects the modeled pass time; under `--zmq-step-ms` it includes
the wait for the step). Scripted answers, canned answers and a prefill rank's
default short-circuit answer (without `--prefill-engine true`) emit no
scheduling events (their batches still carry `timestamp`). Only a gRPC servicer
in front of the rank reads these fields to report `prefill_throughput`; a
gateway connected directly over ZMQ ignores them.

A worker that stops on its own (a port already in use, a rank whose frontend
never bound) is logged and the others keep serving; when the last one stops
the process exits with status 1, so a launcher sees a fleet that serves
nothing as the failed start it is instead of waiting on it. The admin API is
not a worker: it neither counts nor keeps the process up alone.

## Run (canned)

```bash
cargo run --release -p mock-worker -- \
  --http-base-port 9000 --http-count 2000 \
  --grpc-base-port 19000 --grpc-count 0 \
  --model mock-model --gen-ms 5
```

Each worker is one port. Register them against an IGW gateway with
`POST /workers` (`{"url":"http://127.0.0.1:9000"}`, or `grpc://…` with
`connection_mode`/`runtime`/`models` for gRPC). `mock-worker --help` lists
every flag with its default.

## Realistic engine

`--engine realistic` backs each worker with a continuous-batching simulator
([`src/engine.rs`](src/engine.rs)) built the way vLLM schedules, so routing
experiments against it transfer to engines:

- **pass loop** — every pass has a token budget (`--max-batched-tokens`, 8192)
  and a sequence cap (`--max-running`, 256). Running requests go first, each
  taking one decode token or a prefill chunk; then, unless a running request
  was preempted in this pass (matching vLLM's scheduler), the queue is admitted
  FCFS while budget and KV room remain. Between passes the engine handles
  every message that has arrived (a cold-shape hold and the pass it precedes
  count as one pass), and if it is then idle (nothing running, nothing
  waiting, no reset pending) it runs no pass and waits for the next message,
  so a stale abort or publisher restart on an idle engine leaves
  `gen_throughput` and the other averages unchanged. A queued request whose client has gone
  (its stream closed with no abort) leaves the queue at the next pass, without
  a prefill, as a running one does. With `--prefill-first true` (SGLang) a pass
  that contains prefill runs prefill only. Adding `--prefill-plan-ahead true`
  (requires `--prefill-first true`) models an engine that plans its next pass
  while the current one runs: it fixes the next pass whenever a prefill-only
  pass is put together or prefill work (prompts still waiting or a running
  chunked prefill) remains when a pass is put together. Prompts already waiting
  then remain eligible for the following pass (or it runs as a decode pass if
  none is waiting), so prompts arriving during that pass are admitted at
  earliest on the pass after it unless the following pass would be empty; when
  only decode passes run and nothing waits, or while idle, arrivals are
  admitted as before. At the end of each pass the engine publishes the pass's
  shared-tier blocks, cache view, admission records, KV replay entry and load
  snapshot (holding the replay lock until the snapshot is published), and
  hands its KV-event batch to the publisher, before delivering the pass's
  token and completion events, so a reader woken by an event or replaying KV
  batches never observes state older than the pass that made it (live KV
  subscribers still receive the batch asynchronously, after any `delay`
  fault).
- **block-level KV pool** — `--kv-blocks`/`--kv-tokens` physical blocks of
  `--block-size` tokens, keyed by content hash with reference counts; idle
  cached blocks sit in an LRU and are evicted head-first when an allocation
  needs room; a waiting prompt is admitted only when the free and evictable
  blocks could hold all of it beyond its cached blocks (vLLM's
  `scheduler_reserve_full_isl`, a gate read at admission, head-of-line) while
  only the pass's chunk is allocated, the next chunks allocating as they run,
  and a running request that still cannot get a block for its
  next tokens preempts the most recently admitted request (LIFO), which
  recomputes later. A fully cached prompt recomputes its last block; a prefix
  hit on an idle block references it again.
- **KV events** (`SubscribeKvEvents`) — per request within a pass, `Removed`
  for the blocks evicted by its allocation, then one `Stored` per contiguous
  run of blocks it completed (parent-chained, with token ids). Prompt blocks
  store in the prefill pass that finishes them; a block completed by an output
  token (including the first output token) is registered and stored by the next
  pass that computes a token for the same request, and a block completed by a
  request's last output token (or before an abort or disconnect) is never
  stored, while one still unstored at a preemption is dropped and computed
  again on resume, where the resumed prefill stores it. `Removed` fires only
  when the last copy of a hash leaves the pool, `Stored` only when a hash first
  appears; completion and preemption emit nothing. Every event of a pass becomes
  visible at the pass end, so a request arriving mid-pass cannot see that pass's
  blocks. A reset (`POST /admin/reset`) publishes `AllBlocksCleared`.
- **timing** — `--timing polynomial` (default) uses AISimulate's baseline:
  prefill `16.50142 + 1.518344e-2·T + 4.209989e-7·T²` ms over the uncached
  tokens `T` of the pass, decode `max(1, 5.74 + 54.01·u − 25.74·u²)` ms over
  the KV utilisation `u` of the decoding requests; a pass lasts prefill plus
  decode (plus any restore from the shared KV tier, below), and the first
  token of a prefill adds no decode time. Within a busy period each pass ends
  at an absolute monotonic deadline advanced by its modelled duration, so the
  time the mock spends stepping, delivering and waking does not add to the
  model. The deadline restarts from the clock after idle periods, pauses,
  cold-shape holds, or a lag past 50 ms (or past one pass after stepping)
  without catching up, and any pass already at or past its deadline yields to
  the runtime instead of sleeping.
  `--timing linear` is the simpler model: prefill at `--prefill-tps` tokens/s,
  decode `base + per-request · batch` ms.
- **cached tokens** — a request sharing a prefix with cached blocks pays less
  prefill and reports `cached_tokens` (gRPC chunks, HTTP
  `usage.prompt_tokens_details.cached_tokens` on chat and completions and
  `meta_info.cached_tokens` on `/generate`, ZMQ
  `prefill_stats.num_cached_tokens`).
- **shared KV tier** — `--global-l3-blocks <n>` gives the process one LRU
  store of `n` blocks that every engine writes its completed blocks to, as
  engines do behind a 3FS- or Mooncake-style pool; a pass's blocks become
  restorable at its end, as its events become visible. An admitted prompt
  restores the run of blocks the tier holds right after its local prefix
  hit: those blocks take KV room but no token budget, count in
  `cached_tokens`, and add `--global-l3-ms-per-token` per restored token to
  the pass (a synchronous load). The tier is per process (a fleet split over
  several processes has one tier each), and a reset (`POST /admin/reset`)
  leaves it as it is: a restarted engine does not empty a shared store. A
  queued request's `num_waiting_uncached_tokens` leaves out what the tier
  would restore. The tier needs generating workers (a prefill or encode worker
  runs no passes, but a gRPC prefill worker or ZMQ prefill rank under
  `--prefill-engine true` does), `--prefix-cache true` and one main-attention KV cache group
  (`full_attention`, `mla_attention` or `sink_full_attention`): the tier holds
  whole blocks of one group.
- **repeatable output** — `--output-seed prompt` derives synthetic output from
  the complete prompt token sequence, including its partial last block. Equal
  token inputs then produce equal output regardless of transport request ID,
  worker placement, cache warmth, or preemption. Repeated prompts can share
  decode blocks too (stored on the next pass for that request, never for the
  last output token). Request IDs still identify cancellation and records.
  The default `request-id` mode preserves existing stress workloads. This option
  applies to the realistic engine; canned and scripted responses are unchanged.
  Synthetic output remains in the existing token range 100–30099. Where
  `--tokenizer` names local tokenizer files, an ID of that range gives way to
  another when the tokenizer does not decode it to text on its own (an ID
  outside its vocabulary, a special token, a part of a character) or it is an
  end-of-sequence ID; the other IDs stay as drawn. A tokenizer that decodes
  no ID of the range leaves the output as drawn, as does a worker with no
  local tokenizer: a benchmark must then separately verify those IDs against
  its pinned tokenizer and special IDs. The worker logs a warning when local
  tokenizer files give no such table (they do not load, or decode no ID of
  the range); a `--tokenizer` that is no local path stays quiet. A realistic
  `/generate` states `output_ids`, so an HTTP worker's engine takes the same
  table.

| Flag | Default | Meaning |
|------|---------|---------|
| `--timing` | polynomial | `polynomial`, `linear`, or `fit:<path>` (a hardware calibration JSON, below) |
| `--output-seed` | request-id | `prompt` selects output from normalized input tokens for cross-router/retry comparisons |
| `--prefill-poly a,b,c` | AISimulate | prefill ms = a + b·T + c·T² (finite, within ±86400000) |
| `--decode-poly a,b,c` | AISimulate | decode ms = max(1, a + b·u + c·u²) (finite, within ±86400000) |
| `--request-overhead-ms` | 0 | fixed per-request latency added to every event of a stream (TTFT and e2e grow by it, ITL does not; 0 to 86400000) |
| `--prefill-tps` | 8000 | linear model: prefill tokens/s (selects `linear`; finite, at least 1) |
| `--decode-base-ms` | 6.0 | linear model: fixed decode-pass ms (0 to 86400000) |
| `--decode-per-req-ms` | 0.35 | linear model: decode ms per running request (0 to 86400000) |
| `--max-batched-tokens` | 8192 | token budget per pass (must be at least `1` with `--engine realistic`) |
| `--max-running` | 256 | sequences per pass (must be at least `1` with `--engine realistic`) |
| `--kv-tokens` / `--kv-blocks` | 524288 tokens | KV pool capacity |
| `--worker-kv-tokens` | none | `worker=tokens,...`: the named workers' pool capacity instead, at most the fleet's or a calibration's pool, whichever is larger (any size under `--timing linear` or a calibration with `decode_table_vs_batch_ms`, whose decode reads no utilisation; workers named `grpc:<port>`, `http:<port>` or `zmq:<index>`; a data-parallel worker is named once and every rank takes the override). The pool's size is room, not speed: the worker's decode keeps the fleet's pool as its utilisation reference (a calibration's reference when one gave it), so it steps as fast as its peers on the same context. Generating workers only: a prefill or encode worker answers without running its engine, but a gRPC prefill worker or ZMQ prefill rank under `--prefill-engine true` takes it |
| `--worker-pass-time-scale` | none | `worker=factor,...`: every pass of the named workers takes `factor` times the timing model's duration (0.001 to 1000; above 1 a slower engine, below 1 a faster one); the rates the worker reports follow, as a servicer measures them. Named and limited as `--worker-kv-tokens` |
| `--global-l3-blocks` | 0 (off) | capacity of the process-wide shared KV tier, in blocks (above) |
| `--global-l3-ms-per-token` | 0 | pass time per token restored from the shared tier (0 to 86400000) |
| `--block-size` | 16 | cache block/page size (tokens); must match the worker's `kv_block_size` |
| `--prefix-cache` | true | prefix caching + KV events |
| `--prefix-hit-step` | off (block size) | models an engine that reuses a cached prefix in multiples of `<tokens>` (a positive multiple of `--block-size`), coarser than its KV page. With it set, each request's reused prefix (local match plus any shared-tier restore, after the last-block rule) is rounded down to a multiple of the step, governing `cached_tokens` (responses and `/admin/requests`), the prefilled tokens and prefill time, `num_waiting_uncached_tokens`, and `POST /admin/truth/{worker}`; the arrival-time oracle rounds down to the same step. The KV pool's page size, the KV events' `block_size`, and the block size reported by workers and `/admin/fleet` stay `--block-size` |
| `--grpc-kv-events` | true | serve the gRPC subscription to KV-cache events; `false` refuses it as an engine without the call does, so a gateway hears no KV event from the process over gRPC, while the engines keep their prefix cache and the load records stay served (the ZMQ publishers are not touched) |
| `--prefill-first` | false | SGLang-style prefill-only passes |
| `--prefill-plan-ahead` | false | with `--prefill-first true`, fix the next pass whenever a prefill-only pass is put together or prefill work remains waiting when a pass is put together, so arrivals during that pass wait until the pass after (unless the following pass would be empty); requires `--prefill-first true` |
| `--reserve-full-isl` | true | admit a waiting prompt only when the free and evictable blocks could hold all of it beyond its cached blocks, stopping at the first that does not fit (vLLM's `scheduler_reserve_full_isl`: a gate, only the pass's chunk is allocated at admission); `false` skips the gate |
| `--context-length` | 32768 | advertised context length |
| `--media-tokens-per-item` | 0 | prompt tokens each image, audio or video part in the content of a message of an HTTP chat or Messages request adds where the part stands among the words, in the prefill and the usage of a simulated or scripted answer (a canned answer keeps its one prompt token); set, the generate routes also take a body past 2 MiB; 0 reads the prompt by its text alone |
| `--output-prefix-ids` | none | the token ids every output starts with, before the synthetic ids: a stream shaped for a gateway that parses the engine's tokens (a channel header, say); the canned gRPC and ZMQ workers and the realistic engine shape their output with it (the canned HTTP worker does not read it) |
| `--loads-like` | mock | kept for starts that name it: `mock` and `vllm` report the same figures, since the vLLM servicer fills every figure the simulator knows (the queued token-work, the used-token count, the generation throughput and the cache hit rate beside running, waiting, `token_usage` and the maxima) |
| `--supports-vision` | unset | what the gRPC workers' model info says of vision input from their start: the `supports_vision` entry of the info the admin API patches (`/admin/info/{port}`), seeded; unset, an encode worker on the vLLM wire says `true` and every other worker `false` |
| `--admin-port` | off | process-wide admin API (below) |
| `--drain-timeout-secs` | 5 | on SIGTERM or SIGINT: stop accepting, let the requests in flight finish for this long, then exit 0 either way |
| `--prefill-engine` | false | a gRPC prefill worker or ZMQ prefill rank runs each prompt on its engine as a request of no output, so the engine's prefix cache, its request records, its KV events and its load record see the prompt, and the prompt side's completion carries the engine's cached count once the prompt is prefilled (on ZMQ, one terminal output carrying `prefill_stats` and scheduling events); such a worker runs its engine's passes, so it takes `--worker-kv-tokens`, `--worker-pass-time-scale` and `--global-l3-blocks` as a generating worker does; `false` answers without the engine (below) |
| `--kv-events-zmq-base-port` | off | ZMQ KV-event publishers on vLLM's or SGLang's wire; requires `--prefix-cache true`; alone uses stride-2 (`base+2i` PUB, `base+2i+1` ROUTER) (below) |
| `--kv-events-zmq-replay-base-port` | off | paired with `--kv-events-zmq-base-port`, switches to contiguous DP layout (`pub_base+i` PUB, `replay_base+i` ROUTER) matching `engine_servicer` (below) |
| `--kv-cache-groups` | `full_attention` | the KV cache groups a realistic engine publishes, `kind[:window],...`, one to eight of `full_attention`, `mla_attention`, `sink_full_attention`, `sliding_window:<tokens>`, `sliding_window_mla:<tokens>` and `mamba` (at most one of them one of the three main-attention kinds, at any index, and a model without one starts with a window kind; a window kind with its window, the others without): every group's events carry its index, kind and window, a window group stores the window tails and a Mamba group the state blocks ending at both prompt replay boundaries — resend at prompt length minus one and extension at prompt length, floored to the block — plus, when a request is freed on finish, client disconnect, explicit abort or KV-pressure preemption, the single latest computed decode block past the prompt as a dense single-block store (vLLM `v0.35.0`'s default retention and `MambaManager.cache_blocks_on_free`; `_deprioritize_superseded_state` eviction reordering is not modeled in the mock's single pool, and `_mid_block_states` do not occur with one uniform `block_size`) — a sparse store's `token_ids` on the vLLM wire spanning the step's prompt blocks and ending no later than the prompt's last full block (a chunk that does not finish prefill ends at its own last completed block; never carrying a block completed by the first output token; dense when every prompt block of the step is retained), and an eviction is published once per group, every group's in one batch from the mock's one pool where the engine's per-group pools may stagger them; one main-attention group only on the SGLang wire. The mock never emits a free-time `mamba` store that the same batch takes back — neither when a later allocation in the same pass evicts that block nor at a cache reset — where vLLM `v0.35.0` emits the store and then the `BlockRemoved` (via `BlockPool._maybe_evict_cached_block`) or `AllBlocksCleared` (via `Scheduler.reset_prefix_cache`, `_preempt_request` and `BlockPool.reset_prefix_cache`) in one batch; a receiver that applies a batch in order ends in the same state either way. Only a single-block free-time `mamba` store is coalesced (a sparse prefill store with a span is sent unchanged). On a request resumed after a preemption, a sparse store's span still ends no later than the prompt's last full block, where vLLM's would also cover the full blocks of the replayed output (all masked for a sparse group). A full prompt block computed in prefill gains a sparse group's bit and store even when an earlier request already registered the block without that group; a block a group already holds (including any already-registered block in a main-attention group) gets no second store, where vLLM's non-deduplicating pool would emit a duplicate. When a request's computed blocks start with already-registered blocks, a sparse store's span begins at the first computed block and its parent is the block before it (none from block 0), matching vLLM's `cache_full_blocks` over the step's new full blocks. The gRPC stream carries every group's events unfiltered (a servicer's relay forwards every group, a sparse group's store as its hashes; the gateway indexes the main group and keeps the other groups' blocks in a per-worker view that bounds its overlap the way the engine does), and the mock's own prefix hit and `cached_tokens` are the engine's fixed point over its groups (a window group's tail ending at the hit or its leading run, a Mamba group's rightmost state block, iterated until nothing moves). When any sparse group is configured, the last-block rule caps the lookup to blocks within prompt length minus one token before the per-group match at every hit step (including the default step of one block), matching vLLM's `max_cache_hit_length`. A sliding window of `N` tokens needs `ceil((N - 1) / block_size)` contiguous blocks with no floor of one block, so a window of one token retains nothing and matches nothing |

```bash
cargo run --release -p mock-worker -- \
  --engine realistic --grpc-base-port 19000 --grpc-count 8 --model mock-model --admin-port 19100
```

`--timing fit:<path>` replaces the uncalibrated polynomials with a hardware
calibration written by the [`calibrate`](#calibrating-timing) binary (or any
JSON in the same layout). Prefill comes either from a measured
point table (`prefill_table_ms: [[tokens, ms], ...]`, or the map form
`prefill_points_ms: {"<tokens>": {"median_ms": ..}}`), interpolated linearly
and extrapolated with the last slope, together with a pass-total form for
batched prefills (`prefill_pass_ms: {"intercept_ms", "ms_per_token"}`, from a
concurrent sweep): a lone request costs its table value, a pass that prefills
several requests costs the pass-total form and never less than the table
value of its largest request; or, without a table, from the polynomial
`prefill_fit_ms` / `prefill_ms` (`{"a","b","c"}` or `[a,b,c]`). A prefill
point table that repeats a token count fails the load. Decode comes
either from an optional point table over the number of requests decoding
together (`decode_table_vs_batch_ms: [[batch, ms], ...]`, at least two
two-number pairs with distinct `batch >= 1` and `ms` from `0` to `86400000`,
paired with a prefill point table; malformed entries fail loudly instead of
being ignored),
interpolated linearly by the same rule as prefill (the first value below the
first point, linear between points, and the last segment's slope clamped to at
least zero beyond the last point) — when present it replaces the utilisation
polynomial and makes that polynomial optional (`calibrate --decode-batches`
writes this key); or, without the table, from
`decode_fit_vs_utilisation_ms` / `decode_ms` (`{"d","e","f"}` or `[d,e,f]`, ms
over KV utilisation). A pass whose total modelled time (prefill, decode and
shared-tier restore combined) is zero still takes the scheduler's 1 ms floor
while work remains, as with a zero-cost `--timing linear`. Capacity is
`kv_capacity_tokens` or
`kv_capacity_blocks` with `block_size`; `request_overhead_ms` shifts every
event of a stream. Unknown keys are ignored, and `--block-size`,
`--kv-tokens`/`--kv-blocks` and `--request-overhead-ms` given explicitly win
over the file (a restricted pool is, for example, `--kv-blocks 12000
--block-size 16`); with a decode polynomial its utilisation is still read
against the file's `kv_capacity_tokens` so a smaller pool changes how much
fits, not how long a decode step takes, while a file with
`decode_table_vs_batch_ms` does not read utilisation at all (`--worker-pass-time-scale`
still multiplies every pass). The defaults stay AISimulate's uncalibrated
baseline. Calibration timing bounds enforced at load (exit 2): polynomial
coefficients (`prefill_fit_ms`/`prefill_ms`/`prefill`,
`decode_fit_vs_utilisation_ms`/`decode_ms`/`decode`) and
`prefill_pass_ms`/`batched_prefill_ms` `intercept_ms` must be finite and within
±86400000; prefill table times (`prefill_table_ms`/`prefill_points`/`prefill_points_ms`),
`decode_table_vs_batch_ms` times, `prefill_pass_ms`/`batched_prefill_ms`
`ms_per_token`, and `request_overhead_ms`/`per_request_overhead_ms` must be
finite from `0` to `86400000` (non-numeric `request_overhead_ms` or
`prefill_pass_ms` fields are refused rather than defaulted). Startup likewise
refuses float timing flags outside their stated bounds (exit 2), and the engine
caps computed pass durations and request overheads at 24 hours (`86400000` ms)
rather than panicking its task on extreme combinations.

Example calibration file with a decode batch table (illustrative round numbers):

```json
{
  "prefill_table_ms": [[1, 20], [1024, 70], [4096, 100]],
  "decode_table_vs_batch_ms": [[1, 6], [8, 7], [32, 10], [128, 14]],
  "kv_capacity_tokens": 524288
}
```

Agreement with hardware is the caller's problem: AISimulate's published
agreement for these polynomials (mean absolute percentage error 48.5% on TTFT,
28.9% on TPOT) was measured with prefix caching disabled, so cache-hit and
routing effects have no published validation. Treat the simulator as a relative
A/B harness for policies and validate absolute numbers on GPUs.

### KV-event publisher on the engines' ZMQ wire

`--kv-events-zmq-base-port <port>` gives every realistic engine the publisher
vLLM runs (`ZmqEventPublisher` in `vllm/distributed/kv_events.py`), so the
servicers' relays (`crates/engine_servicer`, the Python servicer) can be
exercised end to end without a GPU. It requires `--prefix-cache true` and
supports two port layouts over flat publisher slot `i` (all gRPC worker ranks
first at `worker_index * grpc_dp_size + dp_rank` via `Config::try_kv_zmq_for_grpc`,
then ZMQ ranks starting at `grpc_count * grpc_dp_size` via `Config::try_kv_zmq_for_zmq`):

- **Stride-2 (default when `--kv-events-zmq-base-port` is passed alone):**
  single-rank gRPC workers (`--grpc-dp-size 1`) and ZMQ ranks; slot `i`
  publishes on `base + 2i` (PUB) and answers replay on `base + 2i + 1` (ROUTER).
- **Contiguous DP (`--kv-events-zmq-base-port <pub_base>` +
  `--kv-events-zmq-replay-base-port <replay_base>`):** required for
  `--grpc-dp-size > 1` and matches `engine_servicer::kv_events::rank_sources`;
  slot `i` publishes on `pub_base + i` (PUB) and answers replay on
  `replay_base + i` (ROUTER).

Validation for both layouts rejects `--prefix-cache false`, `--block-size 0`,
zero bases, and `u16` port overflow across all configured slots; stride-2
additionally rejects `--grpc-dp-size > 1`. When `--zmq-start-index` splits one
DP group across sibling processes on the same host, validation reserves slots
`0..zmq_start_index` for the lower sibling ranks sharing those base ports.
Contiguous DP additionally rejects any overlap between the PUB and replay port
ranges (not checked with `--kv-events-replay false`, which binds no ROUTER).

In-process Rust tests can bind sockets ahead of time (including race-free
ephemeral sockets) with `kv_zmq::bind` or `kv_zmq::bind_ephemeral` returning
`kv_zmq::BoundPublisher`, drive publishing via `kv_zmq::run_on` or
`kv_zmq::run_until` (which reject `--block-size 0`, engines without prefix
caching, invalid cache-group configurations, or non-main-attention / multi-group
engines on `Wire::Sglang`), or hand a pre-bound publisher to
`zmq::serve_until_with_kv` (which additionally rejects canned mode,
`engine_index > u16::MAX`, and mismatched `dp_rank`, derives missing `dp_rank`
from the automatic rank rules, and synchronously unbinds sockets on failure or
exit). `kv_zmq::run_frames` binds no sockets, sends live `[topic, seq, payload]`
messages on an `mpsc` channel, answers `kv_zmq::ReplayRequest`s with DEALER
framing, and refuses the same engines as `run_on` synchronously at the call
rather than when awaited. `grpc::serve_until` and
`grpc::serve_with_listener_until` reject
realistic KV publishing when the listener port is below `--grpc-base-port` and
pre-bind all `grpc_dp_size` rank publishers before registering (rolling back
earlier ranks on partial bind failure), `zmq::serve_until` /
`zmq::serve_until_with_kv` populate `EngineCoreReadyResponse.kv_events_config`
with the bound publisher's concrete endpoints (rewriting wildcard bind hosts
`0.0.0.0`/`::`/`*` to loopback for `ipc://` and loopback TCP handshakes, and
leaving it `None` when unconfigured, canned, or wildcard-bound over a
remote/wildcard TCP handshake), and all spawned rank publishers
synchronously unbind on normal exit, drain, or input error and abort on task
cancellation.

- PUB frames: `[topic, sequence as u64 big-endian, msgpack]`, the sequence
  counting from 0 per publisher (`--kv-events-topic`, empty by default as
  vLLM's).
- Payload: vLLM's `EventBatch`, `[ts, events, data_parallel_rank]`; events are
  tagged maps in vLLM's field order with its `omit_defaults`: `BlockStored`
  (`type`, `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`,
  `lora_id`, `medium: "GPU"`, `lora_name`, `extra_keys` when any block carries
  extra keys (for each block, in vLLM's order: the adapter's name,
  `[identifier, offset]` for each media item the block overlaps, and the salt
  on sequence block 0 alone; a block with none carries `nil` and a store with
  none omits the field, so the relay takes a child store's salt from its parent
  and forwards a parentless store without block 0 unsalted),
  `group_idx`,
  `kv_cache_spec_kind` and, for a window group, `kv_cache_spec_sliding_window`;
  one store per cache group of `--kv-cache-groups` (split when a sparse group
  already holds a block in the middle of a run), a sparse group's store
  carrying the run's prompt full-block `token_ids` span (ending at the last
  stored block and no later than the prompt's last full block, including on a
  request resumed after preemption where vLLM's span also covers full blocks of
  replayed output that are masked for a sparse group) while its `block_hashes`
  name only the retained blocks the group does not yet hold, as the engine's
  `cache_full_blocks` writes a masked group, while a Mamba group's on-free
  decode store is emitted as a dense single-block `BlockStored` carrying that
  block's `token_ids`, its own `extra_keys` and adapter fields, and the
  preceding block as `parent_block_hash`, or nil at block 0), `BlockRemoved` (`type`,
  `block_hashes`, `medium`, `group_idx`), `AllBlocksCleared` (`type`). Block
  hashes are unsigned 64-bit integers (vLLM's int form of the same bits the
  gRPC stream carries signed).
- Replay (`--kv-events-replay`, on by default): a DEALER sends
  `[b"", start as 8 bytes big-endian]`; the ROUTER answers every buffered
  batch from `start` as `[b"", topic, seq, payload]` and then
  `[b"", b"", END, b""]` with END = eight 0xff bytes; the last
  `--kv-events-buffer-steps` (10000) batches are kept.

`--kv-events-wire sglang` speaks SGLang's publisher instead: signed 64-bit
hashes (SGLang takes the first eight digest bytes signed), `BlockStored` with
only `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, `lora_id`
and, when salted, `cache_salt`
(one per radix node: here one per contiguous run a request completed),
`BlockRemoved` with one node's hashes (here one per evicted block), an
`attn_dp_rank` that names the rank of a multi-rank gRPC worker
(`--grpc-dp-size > 1`), a ZMQ rank past rank 0, or one of several ZMQ ranks of
the process (as SGLang names it under attention DP) and is nil otherwise (a
single-rank gRPC worker, or a ZMQ rank 0 alone in its process, also as rank 0
of a group split over processes), an
`AllBlocksCleared` batch at startup as the scheduler
publishes, and replay replies without the topic frame (`[b"", seq, payload]`,
then `[b"", END, b""]`).

The unit tests decode both wires with the Rust relay's own normalizer
(`engine_servicer::kv_wire`), so a change on either side shows up here.

### Admin API

`--admin-port` serves the ground truth a routing benchmark needs and real
engines do not expose:

- `GET /admin/health` — `ok`;
- `GET /admin/fleet` — every worker of the process (`grpc:<port>` /
  `http:<port>` / `zmq:<index>`): a realistic engine with cache size, load,
  cached blocks and preemptions under `"engine": "realistic"` and, in a
  canned process, each listener with its name under `"engine": "canned"`
  and, on an HTTP or gRPC worker, `requests`: the generation requests that
  reached it since the process started, one it refused for its rendezvous,
  HTTP OpenAI non-positive `max_tokens`, or
  failed by a fault hook included, one its server could not read (a message
  the wire refuses, a body over the size limit) or a vLLM gRPC entry refusal
  of the transfer fields (`kv_transfer_params_json` that is empty, not JSON,
  or JSON other than an object, or a legacy `kv_transfer_params` pair with
  an empty `remote_host` or a `remote_port` outside 1–65535, in every role)
  left out (a realistic
  process lists its engines alone, since a listener
  registers before its engine spawns; a listener joins the fleet once its
  bootstrap port, when it has one, is bound, so a worker that stopped at
  that bind is never listed); with the shared KV tier on, `global_l3` beside
  them: `blocks`, what the tier holds, and `restored_tokens`, every token
  restored from it (a preempted request's restores on re-admission included,
  which its record does not count);
- `GET /admin/requests?since=<seq>&limit=<n>` — admitted requests with the
  serving worker, prompt/cached tokens (`restored_tokens`: those of the cached
  tokens restored from the shared KV tier), queue wait and the **arrival-time
  oracle**: the most cached tokens any worker of the process held when the
  request arrived, with the shared tier on counting what the worker would
  restore after its own hit (the best a router could have obtained). A ZMQ rank
  that has ended (`engine-dead`, clean drain, a closed input, or abort), as
  well as a stopped or aborted gRPC or HTTP worker's ranks, leaves other
  workers' arrival-time oracle while remaining in the admin fleet and summary
  counts. Join on the
  gateway's response `id`. `injected_failures` beside the records counts, per
  worker, the requests the `fail` hook answered before admission (they left no
  record) and the streams it cut;
- `GET /admin/received/{worker}?since=<seq>&limit=<n>` — one receipt for each
  generation request that reached the worker (`all`: every worker), filed
  as the request arrives, by the counting rule of `requests` above (so an HTTP
  OpenAI non-positive `max_tokens` 400 counts as an arrival and files a receipt
  like the HTTP rendezvous 400 without moving any serving counter, whereas vLLM
  gRPC entry refusals of `kv_transfer_params_json` or legacy
  `kv_transfer_params` never reach the counters and leave no receipt in any
  role, while a decode worker's
  missing-rendezvous refusal files one). The two
  agree but for one case: on the TokenSpeed wire a prefill request waits for
  its encode side ahead of its count, so a request that the wait ends has a
  receipt and no count. `records` holds the receipts with `seq` greater than
  `since` (default 0), oldest first, up to `limit` (default 100,000). Pass
  `next` as the next `since`. The process keeps the newest 500,000
  receipts. A ZMQ rank counts no `requests` and has no receipts;
- `GET /admin/cache/{worker}` — the worker's cached block keys;
- `GET /admin/ops/{worker}` — what the gateway's admin fan-out reached on the
  worker: `flushes`, `profiles_started`, `profiles_stopped`, whether a run is
  `profiling`, the `last_trace` written, and beside them `requests`, the
  generation requests the worker received, in either engine mode, and
  `aborts`, the requests it was told to stop: their `count` and the newest
  256 `request_ids`, oldest first. Each id a gRPC `Abort` names counts
  once, whether or not the worker still serves it. An HTTP request counts
  when its client closes the connection before the answer's end, under the
  body's `rid`, else its `x-request-id` header, else an empty string (on a
  realistic worker this also aborts the request on the engine at once, as an
  injected `after_tokens` worker cut does without incrementing `aborts`).
  `calls` counts the calls for the worker's data as they arrive, answered
  or refused (on gRPC, the API-key check's refusals too), one key a method
  and zero until called. On gRPC they are `get_loads`, `get_tokenizer`,
  `get_model_info`, `get_server_info`, `health` (the wire's `HealthCheck`,
  or a `grpc.health.v1` check or watch) and `subscribe_kv_events` (each
  subscription, opened or refused). On HTTP they are
  `http_health` (`/health`, `/health_generate`), `http_load` (`/v1/loads`),
  `http_server_info` and `http_model_info`. A reset does not clear them
  (`all`: every worker);
- `POST /admin/load/{worker}` — state the worker's load: the fields of a
  JSON object stand in every load report of the worker, in the place of its
  own counts, until a later statement replaces them all or `DELETE` clears
  them. It takes `num_running_reqs`, `num_waiting_reqs`,
  `num_waiting_uncached_tokens`, `num_used_tokens`, `max_total_num_tokens`,
  `max_running_requests`, `token_usage`, `active_token_usage`,
  `num_resident_tokens` and `values`. Each named value has a `name` and a
  `value`, with an optional `unit` and `age_ms`. Common fields apply to
  every rank. An optional `ranks` array has one object per rank, in order,
  whose fields take precedence on that rank. A count is not negative. A
  body it cannot read is answered 400 with the field's name, and what was
  stated stands. The name is known while the worker serves;
- `GET /admin/load/{worker}` — read the worker's name and its `stated` body,
  or `null` when clear. All three calls answer in this shape and accept
  `all` for an array of these objects under `workers`;
- `DELETE /admin/load/{worker}` — clear the statement so each report carries
  the worker's own figures again;
- `POST /admin/reset[/{worker}]` — clear caches and publish `AllBlocksCleared`
  (an engine restart, to the index).

A test reads the receipts to see which worker received each request and in
what order. Each receipt names the `worker` and its `role` (null on a regular
worker). The `request_id` holds the gRPC id with its pair suffix or the HTTP
body's `rid` (empty when absent). The HTTP header is in `x_request_id`,
null when absent and on gRPC.
Use `seq` within a process and compare `arrived_unix_ns` across the processes
of a prefill and a decode worker.

A test's script can make workers report full, then free, at moments of its
own choosing. Each wire reports the stated fields it carries. Fields the
script leaves out follow the worker's own load and its configured named values.
A statement is laid over the report the load hooks leave: a stated field
shows at once under `load-lag` and `load-freeze`, while `load-fail` still
fails a poll and `load-mute` still stops the pushed reports. A ZMQ rank
states its load on its request outputs alone. A canned rank sends no stats
until a test first states its load. From then on every output of a rank
carries its stats, the stated fields over its own counts, also after
`DELETE`: a gateway keeps a rank's last stats until the next ones come. An
output states what stands as it goes out, on a rank that sends in steps as
each step does. A canned rank counts a request as running from the moment
its add reaches the rank (behind `--zmq-add-delay-ms`, if set) through its
last output or frontend abort. A prefill rank answers as it reads the add, so its answer
counts the request only where it goes out behind that delay. The gateway's
ZMQ client zeroes a rank's running and waiting counts once none of its
requests is open there, so a test reads those two while a request is still
open on the rank.

**Tokenizer note (gRPC):** the gateway tokenizes prompts before routing, so it
needs a real tokenizer for the model. Register each worker with a tokenizer
label, e.g. `"labels":{"tokenizer_path":"gpt2"}`, and a `"kv_block_size":16`, and
do **not** pass `--disable-tokenizer-autoload`. (HTTP workers need no tokenizer
but cannot drive event-driven `cache_aware`, which requires token ids.)

### Fault hooks

All under the admin API; `{worker}` is a worker name (`grpc:<port>`,
`http:<port>`, `zmq:<index>`) or `all`. The name of a gRPC worker with
data-parallel ranks addresses each of its ranks (engines of their own, named
`grpc:<port>:r<k>`), and a rank's name that rank alone (a scripted answer
excepted: see `pause` below). A hook applies to every KV-event
transport of the worker (gRPC `SubscribeKvEvents` and the ZMQ publisher alike)
and answers with the worker's hook state (`drop_pending`, `drop_unreplayable_pending`, `dropped_total`,
`dropped_unreplayable_total`, `delay_ms`, `admit_delay_ms`, `admit_per_sec`, `cold_shape_ms`, `load_lag_ms`, `load_frozen`, `paused`, `generation`,
`restarts`, `replay_page_cap`, `replay_drop_pending`, `replay_dropped_total`, and the request fault's `fail_status`, `fail_pending`,
`fail_secs_left`, `fail_after_tokens`, `fail_finish_error`, `fail_error_code`,
`fail_error_message`, `fail_error_retryable`, `fail_stall_ms`, `failed_total`,
`cut_total`, `stalled_total`, `load_fail_status`, `load_muted`). The hooks need `--engine realistic`: the canned
path has no engine to hook.

| Hook | Effect |
|------|--------|
| `POST /admin/fault/{worker}/drop?batches=N` | the next N event batches are not published (lost on the wire; they stay in the replay buffer, so a gap replay recovers them) |
| `POST /admin/fault/{worker}/delay?ms=D` | every batch is published D ms after its pass ends, or D ms after an abort that emits an on-free Mamba store (0 clears) |
| `POST /admin/fault/{worker}/admit-delay?ms=D` | every new gRPC request is held D ms before the engine sees it (0 clears): the gateway has dispatched it, the load record does not count it yet, as a backlog in transit between the two would behave |
| `POST /admin/fault/{worker}/admit-rate?per_sec=R` | at most R new gRPC requests per second enter the engine (0 clears); the rest wait their turn, unseen by the load record: a throttled input path whose backlog grows while the gateway keeps sending |
| `POST /admin/fault/{worker}/cold-shape?ms=D` | the engine holds D ms before the pass that first runs a prompt longer than any it has run (0 clears): a kernel built for a new shape. It produces nothing meanwhile, its load record keeps flowing with its silence growing; paid once per new longest prompt, and the lengths run before the hook was set count as run. The hold and the pass it precedes are one step; what arrives during the hold is read after that pass |
| `POST /admin/fault/{worker}/load-lag?ms=D` | every load report of the worker (`GetLoads`, `/v1/loads`, the pushed load record, a ZMQ rank's scheduler stats) states the counts the engine published D ms before the report is read (0 clears; a minute at most, a larger D is taken as 60000): an engine whose counters trail its intake. The requests are served on time, and what a servicer counts itself (the pushed record's silence and pending prefill tokens) does not trail, and `GET /admin/fleet` keeps stating the engine's own counts. The report that stood when the lag was set is stated for the first D ms; a lag set over a set one keeps its history |
| `POST /admin/fault/{worker}/load-freeze?on=true` | every load report of the worker (`GetLoads`, `/v1/loads`, the pushed load record, a ZMQ rank's scheduler stats) states what a report read when the hook was set, until `on=false`: an engine that serves its requests while its counters stand still. The requests are served, what a servicer counts itself (the pushed record's silence and pending prefill tokens) moves on, and `GET /admin/fleet` keeps stating the engine's own counts. Set under a `load-lag`, the trailing report of that moment stands, and a `load-lag` set while the hook is on starts from the engine's own counts of that moment, which a report states once the hook is off; set again while it is set, the report that stands stays |
| `POST /admin/fault/{worker}/restart-publisher` | the publisher restarts: gRPC sequence numbers start over at 1 and the ZMQ sequence at 0, the replay buffers are emptied, the cache is kept (no `AllBlocksCleared`); `generation` increments; until the rank publishes again, a new gRPC subscription first gets an empty batch at sequence 0 with the rank's new `publisher_incarnation`; a resume carrying the old one is refused with `OUT_OF_RANGE`. Every selected rank is asked at the same time; where one has not applied the restart within 2 s the answer is 504 (it stays queued and may apply later), where its engine has stopped or its rank has ended 503 (504 wins where both occur), and the body names each such rank. When a retired or stopped rank is replaced by a live rank of the same name (or a gRPC worker rebound on the same port with any DP width), fault selectors target the current registration |
| `POST /admin/fault/{worker}/pause` | the engine freezes after its current pass: no passes, no tokens, no events other than an aborted request's on-free Mamba store; requests queue (and count as waiting); health and `GetLoads` keep answering. On a gRPC worker that runs an engine a scripted answer waits too: it is taken from the queue when it arrives and sent at the resume, and a pause of any one rank holds every scripted answer of the worker. An HTTP or ZMQ worker sends its scripted answer as before |
| `POST /admin/fault/{worker}/resume` | the engine runs again |
| `POST /admin/fault/{worker}/fail?status=S[&count=N\|&secs=T][&after_tokens=K][&stall_ms=M][&finish=error][&error_code=C[&error_message=MSG][&error_retryable=true\|false]]` | the worker answers status S (400-599) instead of serving: the next N requests, every request for T seconds, or every request until cleared; an HTTP worker answers the status with `{"error": {"message": "injected", "type": "fault", "param": null, "code": S}}`, a gRPC worker the status code the gateway maps back to it (429 `resource_exhausted`, 500 `internal`, 502/503 `unavailable`, 504 `deadline_exceeded`), and a realistic ZMQ rank sends one token-less `Error` batch with `finished_requests` naming the request and `error` unset unless `error_code` is given (the ZMQ wire carries no status number; the gateway maps a bare `Error` finish to HTTP 500 `worker_stream_failed` or an SSE `stream_error` followed by `[DONE]`). Before admission, so the request never counts as served and leaves no record. With `after_tokens=K` the request is admitted and served for K tokens, then the stream is cut with S (the gRPC trailer; an HTTP body that ends without its finish frame; on regular or decode ZMQ ranks, the rank lowers the request's engine token limit to `K + 1` when it asks for more, so the engine runs it for `K + 1` tokens and ends it as a request that reached its limit, while the wire sends `K` tokens and one token-less `Error` batch whose `finished_requests` follows `include_finished_set`, identical to `finish=error`; on a ZMQ prefill rank, `after_tokens=K` with a status refuses before the engine with `finished_requests`, while `finish=error` wins over a status and follows `include_finished_set` — see [Prefill/decode roles](#prefilldecode-roles)): the non-retryable case, for a duplication check (a non-streaming HTTP request is answered with S after K tokens instead, which the gateway may retry: the duplicated-work case). On the gRPC worker 408 reads back at the gateway as 504 and 502 as 503 (both retryable), 499 as 502 (`cancelled`, retryable), any other 4xx as 400. `finish=error` ends the stream the way an engine that failed the request does, with no status needed: a gRPC worker sends a `Complete` whose finish reason is `error` after K tokens (0 when `after_tokens` is unset), a ZMQ rank sends the same token-less `Error` terminal as `after_tokens=K` (on a prefill rank, one empty `Error` batch whose `finished_requests` follows `include_finished_set`), the shape the gateway turns into a stream error for the client; on a streamed `/v1/chat/completions` or `/v1/completions` request a realistic HTTP worker sends one in-band SSE frame carrying vLLM's error object (`{"error": {"message": "Internal server error", "type": "InternalServerError", "param": null, "code": 500}}`) followed by `data: [DONE]` on the open HTTP 200 (with no trailing usage chunk) after K tokens and frees the request on the engine, while non-streamed HTTP answers, `/generate`, and `/v1/messages` still answer or cut with 500. `error_code=C` (any non-empty string; requires a non-zero `status` or `finish=error`) attaches vLLM's `RequestError` (`code`, `message` defaulting to `"injected"`, `retryable` defaulting to `false`; `error_message` and `error_retryable` require `error_code`) to a realistic ZMQ rank's `Error` output alone (never to token outputs, `Stop`, `Length`, or `Abort`; regular, decode, and prefill ranks alike; HTTP and gRPC workers accept, store, and report these fields in `GET /admin/fault/{worker}` and ignore them on their wires). On ZMQ, `error_code=validation_error` reaches the adapter as `InvalidArgument` (and `"Invalid structured outputs: ..."` as `unsupported_constraint`), while other codes (including `engine_paused`) fall back to `Internal`; note that unlike real vLLM's unscheduled grammar-compile refusal, a ZMQ `finish=error` (except under `--prefill-engine false`, which short-circuits before the engine) or regular/decode `after_tokens=K` request was scheduled on the mock engine (carrying a `Scheduled` event and running `K + 1` tokens on regular/decode ranks, while a prefill rank's status + `after_tokens=K` is refused before the engine with `finished_requests` set). `stall_ms=M` holds the request M ms first (on ZMQ, without blocking other requests, and a frontend `Abort` cancels it silently before admission); `status=0&stall_ms=M` stalls and then serves. `status=0` alone clears. Known ZMQ limit: `pause` itself queues new requests and never refuses with `engine_paused` |
| `POST /admin/fault/{worker}/load-fail?status=S` | every load poll of the worker is answered with status S (400-599) instead of a report, until `status=0`: `/v1/loads` answers S with the `fail` hook's body, `GetLoads` the status code the `fail` hook maps S to (501 `unimplemented`, a worker that does not implement the call; 502/503 `unavailable`; 422 the code alone, with no constraint trailer). A data-parallel rank under the hook has no row in the worker's answer, and a poll the hook leaves with no row is answered with S. The requests are served, and what the worker pushes (the load record, a ZMQ rank's scheduler stats) is no poll and keeps flowing: a worker whose load call fails or is missing, and once cleared one that reports again. A gateway's load monitor takes a `/v1/loads` answered 404, 405 or 501 as a route the worker does not have and asks it no more until the worker leaves the ready state, is replaced or is removed: 503 is the status for a poll that is to come back |
| `POST /admin/fault/{worker}/load-mute?on=true\|false` | while `on=true` the worker pushes no load report: a batch of its KV events goes out without a load record (its sequence still counts as the rank's last), no `load_only` batch of it is sent on an event stream or on a `loads_only` subscription, and a ZMQ rank's request outputs carry no scheduler stats (a rank that sends in steps, `--zmq-step-ms`, may still send the stats it took before the hook was set with the step under way). Its load polls (`/v1/loads`, `GetLoads`) are answered and its requests are served: a worker whose pushed reports stop, so that the last one a gateway holds ages. An HTTP worker pushes none and the hook changes nothing there. `on=false` and the worker reports as before, on the batches that carry a report: its next batch of events, its next `load_only` batch once the record moved from the last one sent or the rank's heartbeat is due, and a ZMQ rank's next request output that carries stats |
| `GET /admin/fault/{worker}` | the hooks' current state (pending drops, delay, restarts, paused, generation, the request fault and its counts) |
| `POST /admin/zmq/{worker}/engine-dead` | ends the named ZMQ rank (`zmq:<index>`, realistic or canned; not `all`, `404` once gone) with vLLM's single raw 16-byte `ENGINE_CORE_DEAD` frame on its output socket, after any already-sent batches and with no per-request `Error`/`Abort` output, leaving other ranks, workers and the admin API running (when it was the process's last worker, the process exits with status 1); knows the rank once it starts dialing the frontend (after binding its local sockets), so called before the rank has connected it answers `200` and the rank completes its handshake and sends the frame as its first message (`GET /admin/zmq/{worker}` still answers `404` until the rank has connected) |
| `POST /admin/reset/{worker}` | (already there) clear the cache and publish `AllBlocksCleared` |

### Truth endpoints

| Endpoint | Answer |
|----------|--------|
| `POST /admin/truth/{worker}` with `{"token_ids": [...]}` | what the worker would serve from cache for that prompt right now: `cached_tokens`, `cached_blocks`, `restored_tokens`, `block_size` (the engine's own prefix match and, with the shared KV tier on, the run the tier holds after it, as `restored_tokens`; last-block rule included); queries the unsalted cache — the ids are read as sent, with no media item or `cache_salt` beside them, so of a prompt with media it reads only the blocks in front of the first item, and nothing of a prompt salted by hashes or `cache_salt` |
| `GET /admin/truth` | per worker, over every admitted request: `requests`, `prompt_tokens`, `cached_tokens`, `oracle_tokens`, `restored_tokens` (the shared tier's share of `cached_tokens`), so a gateway's hit-rate claim can be checked against what the engines actually served; `injected_failures` and `cut_streams` count what the `fail` hook refused before admission and cut after output |
| `GET /admin/zmq/{worker}` | a ZMQ rank's output counts since it connected: `batch_messages`, the messages that carried request outputs, and `outputs`, the outputs in them (one per message without a step period, several with one; a utility reply is neither); cumulative, `POST /admin/reset` does not clear them; a rank name, not `all` |

A circuit-breaker or retry drill arms `fail` on one worker (`status=503&count=N`
for exactly N failures inside the breaker's window, `secs=T` for a worker that
stays up but failing), sends requests through the gateway and reads
`failed_total` against the gateway's retry and breaker metrics; a retried
request that reached a worker shows in `/admin/requests` once per admission,
so `requests` there against `injected_failures` tells retried attempts from
duplicated work. `status=499` makes a gRPC worker answer `cancelled`, the code
a call gets when the worker's connection closes under it (a worker dying as
the request arrives); an HTTP worker answers the bare 499.

## Prefill/decode roles

`--worker-type prefill|decode` gives a process's HTTP workers alone, or its
gRPC workers and ZMQ ranks together, a role in a disaggregated fleet, so a
gateway in PD mode (`--prefill <url> <bootstrap port> --decode <url>`) runs
with no engine behind it. The
gateway detects the mock by the scheduler service it serves (or, on the HTTP
wire, by its model list) and runs that wire's PD protocol: both sides get the
same request, with the rendezvous the gateway mints (the wire's rendezvous
field on the gRPC wires, named below; `bootstrap_host`, `bootstrap_port` and
`bootstrap_room` in the request body on the HTTP wire, whose PD router is its
own code path), and the client reads the decode side's output.

A ZMQ rank declares the role in its handshake's ready response as the engines
do (`disaggregation_mode`, the request types it takes, and for a prefill the
`bootstrap_host` and `bootstrap_port` of the port it binds, numbered after
the gRPC workers: rank `I`, counting `--zmq-start-index`, binds
`base + grpc_count + I` of `--bootstrap-base-port <base>`), which is where a
gateway checks a worker registered for a role. A ZMQ prefill rank needs the
base port: its handshake is the only place the port reaches the gateway, so
the flags are refused without one. A prefill rank answers the prompt side
alone, as on the gRPC wires; the vLLM dialect's request carries no
rendezvous, so there is none to read. The encode role stays the gRPC wire's.

- A **prefill** worker answers every request with the prompt side's
  completion alone (`prompt_tokens`, no output, `stop`), ahead of the script
  and of either engine mode, and advertises `disaggregation_mode: prefill`
  (in its server args on the gRPC wires, in `/server_info` on the HTTP wire).
  On HTTP `POST /generate`, that completion uses the native shape (`text: ""`,
  `output_ids: []`, `meta_info`, followed by `[DONE]` when streamed) rather
  than an OpenAI chat object. When a `/generate` request sets
  `return_logprob: true` (canned, realistic, or scripted, streamed or not, text,
  media `messages`, or flat `input_ids`), a prefill or regular (no-role) worker
  populates `meta_info.input_token_logprobs` on every frame in SGLang v0.5.21's
  `[logprob_or_null, token_id, text_or_null]` shape over the request's prompt
  tokens (`prompt_len`, the token count the mock derived from the request):
  the first entry of the returned slice carries `null` log-probability,
  subsequent entries use the mock's fixed `-0.1`, text is `null` unless
  `return_text_in_logprobs: true` (where words align to their own tokens and
  tokens without a word such as flat `input_ids` or media tokens carry the
  placeholder `"x"`), and `logprob_start_len` bounds and entry counts follow
  `prompt_len` rather than the reported `prompt_tokens` (omitted, `null`, `-1`,
  or equal to `prompt_len` yields `[]`, `0 <= k < prompt_len` yields
  `prompt_len - k` entries from token `k`, and a non-integer or
  `k > prompt_len` returns HTTP 400 before any frame, fault hook, or script
  entry while still counting in `requests` and `/admin/received` like the other
  HTTP 400s). A canned `/generate` answer with `return_logprob: true` also
  reports `prompt_len` as `meta_info.prompt_tokens` (without `return_logprob`,
  canned answers keep `prompt_tokens: 1` and `input_token_logprobs: null`); a
  scripted answer that overrides `prompt_tokens` changes only the reported count
  and not `prompt_len`. A decode worker emits `[]` on every frame so non-streamed
  PD logprob merges receive two arrays; when `return_logprob` is absent or
  `false`, answers are unchanged. Known limits on HTTP `/generate`: no first
  sampled token or `length` finish on prefill, no KV transfer parameters, on a
  streamed request through the gateway's HTTP PD router the prefill worker
  answers in SSE (as SGLang does) while the gateway's merge parses the prefill
  response only as a single JSON body (`pd_router.rs:1326-1327, 2532-2543`), so
  the merged stream carries only the decode worker's `[]`,
  `logprob_start_len` HTTP 400 responses use the mock's error object and answer
  HTTP 400 on streams rather than SGLang's error body or SSE abort frame +
  `[DONE]` (SGLang `http_server.py:613-668, 2143-2147`,
  `tokenizer_manager.py:1800-1806`), `token_ids_logprob` (which alters SGLang's
  default `logprob_start_len` rule at `scheduler.py:3048`) and
  `output_token_logprobs` are not populated, a request whose `input_ids` is a
  batch of id lists gets no `input_token_logprobs` and no `logprob_start_len`
  check here (SGLang v0.5.21 answers each item of a batch with its own list at
  `io_struct.py:611-618, 772-777` and `tokenizer_manager.py:1959-2099`, and
  refuses an array that mixes ids and lists with HTTP 400 at `io_struct.py:182`
  and `http_server.py:613-668`, whereas the mock treats any nested array as a
  batch pending separate batch support), and under an armed `finish=error` a
  bare `error` string appears as `meta_info.finish_reason`, where SGLang writes
  a `{"type": ...}` object.
  With `--bootstrap-base-port <port>`, worker `i` also binds `port + i`,
  where a decode partner's engine would rendezvous for the KV handoff: it
  accepts and closes each connection (the gateway probes the port once the
  worker is registered) and advertises it as
  `disaggregation_bootstrap_port`. A test that serves a gRPC worker
  in-process can bind that port itself and hand the listener over
  (`grpc::serve_with_listeners_until`), so the number is never free between
  the pick and the bind; a listener on another port than the worker numbers
  stops the worker.
  With `--prefill-engine true` a realistic gRPC prefill worker or ZMQ
  prefill rank first runs the prompt on its engine as a request of no
  output, as a regular worker prefills it: the prefix cache holds the
  prompt, `/admin/requests` records it with its cached and oracle tokens,
  the KV events name its blocks and the load record sees the pass (on gRPC
  it also counts pending prefill until its answer stream is read to the
  engine's end or dropped). On gRPC the answer is the same completion, sent
  once the engine has prefilled the prompt (the engine's prefill time in
  place of `--gen-ms`), with the engine's `cached_tokens`; an armed
  `finish=error` ends it with `error` whatever the engine's end, and with
  none armed a prompt the engine aborts ends with `abort`. On ZMQ the rank
  skips any queued script and ends the request with one terminal output
  carrying no tokens, `Stop` where the engine reached its zero-token limit
  (`Abort` or `Error` unchanged), `prefill_stats` (omitted on `Abort` or
  `Error`), the scheduling events, and `scheduler_stats`; without the flag it
  short-circuits without the engine. The flag needs `--engine realistic` and
  `--worker-type prefill` on gRPC workers or ZMQ ranks: an HTTP worker in the
  prefill role answers without the engine.
- A **decode** worker generates as a regular worker (canned, realistic or
  scripted: the answers a test states go to the decode side) and advertises
  `disaggregation_mode: decode`.

- Either side refuses a request that carries no rendezvous, as the engines'
  disaggregated servers answer one: on the HTTP wire a 400 for a missing
  `bootstrap_room` (except on `/v1/chat/completions` and `/v1/completions`,
  where a role worker also accepts a vLLM hand-off request carrying a
  `kv_transfer_params` JSON object without a non-null `bootstrap_room`,
  answering 200 instead of 400 even under the default connector; a request with
  neither field still answers 400, where real vLLM would compute the prompt
  locally, and an HTTP decode worker does not validate peer keys), on the gRPC
  wires `InvalidArgument` for a missing `kv_bootstrap_info` (TokenSpeed),
  `disaggregated_params` (SGLang) or `kv_transfer_params_json` (vLLM; a valid
  legacy `kv_transfer_params` pair is also taken), or for a named rendezvous
  without a host or a port (a room
  of 0 is one the gateway can mint, and is taken). On the
  vLLM wire the decode side alone refuses: the gateway names the pair to it,
  and the prefill request carries the connector's parameters only when a
  connector relays them. A prefill worker refuses one whose bootstrap port is
  not the port it bound: its decode partner would rendezvous elsewhere for
  the handoff this mock stands in for. On the HTTP wire a missing or null
  `bootstrap_port` reads as the engines' default, 8998 (what the gateway sends
  for a prefill worker registered without a port): the worker on that port
  takes it, one on another refuses it.

- `--kv-connector mooncake|nixl|moriio` (default `mooncake`; also accepts
  `MooncakeConnector`, `NixlConnector`, `MoRIIOConnector`; non-default values
  require `--worker-type prefill` or `decode`; resolved in order from
  `POST /admin/info/{port}`, `--server-arg kv_connector=...`, and
  `--kv-connector`, where the first present source decides and an unknown name
  yields no parameters without falling through) sets the default `kv_connector`
  in vLLM gRPC `GetServerInfo` (leaving HTTP `/server_info` unchanged) and
  selects what an HTTP prefill worker returns on a `/v1/chat/completions` or
  `/v1/completions` hand-off request carrying
  `kv_transfer_params.do_remote_decode: true` without a non-null
  `bootstrap_room` (one token `"x"`, `finish_reason: "length"`, usage
  `prompt_tokens + 1`, and top-level `kv_transfer_params`) and what a vLLM gRPC
  prefill worker returns on `GenerateComplete` for a request carrying a
  `kv_transfer_params_json` object with `do_remote_decode: true` (populating
  `kv_transfer_params_json` with `remote_prefill_cached_tokens` set to the
  answer's `cached_tokens`, and mirroring legacy `kv_transfer_params` when
  `remote_host` is non-empty and `remote_port` is in 1–65535): NIXL (port 5600)
  or MoRI-IO (ports `moriio_handshake_port` / `moriio_notify_port` resolved
  from `POST /admin/info/{port}` passing over non-port values, then
  `--server-arg` validated at startup as a port in 1–65535 with whitespace
  trimmed, then defaults 6301/61005; omitted when the request lacks
  `transfer_id`), omitting `kv_transfer_params` for Mooncake and whenever the
  prefill does not complete normally (including `finish=error` and an aborted
  `--prefill-engine true` prefill). A `kv_engine_id` admin override is
  converted to text on both HTTP and vLLM gRPC hand-offs the same way as gRPC
  `GetServerInfo` (strings as-is, other JSON values via JSON text; an empty
  string still falls back to `--server-arg`, then the worker name). Known
  limits: the hand-off echoes the request's pinned
  `remote_dp_rank` and `remote_dp_size` (vLLM reports its own rank), uses
  stand-in `remote_block_ids: [[1]]`, answers a prefill request carrying
  `kv_transfer_params` without `do_remote_decode: true` with the plain
  prompt-side completion (where vLLM would generate), sums multi-list token-ID
  completion batches into `usage.prompt_tokens` and NIXL `remote_num_tokens`
  while still serving one choice, keeps `bootstrap_room`
  prefill answers as zero-token `"stop"` (including when `kv_transfer_params`
  is also present), keeps vLLM gRPC prefill answers at 0 output tokens and
  `"stop"` (the gateway's sequential PD path ignores those fields and reads
  `cached_tokens` and `kv_transfer_params_json`), emits MoRI-IO
  parameters on vLLM gRPC as the engine does even though the gateway refuses MoRI-IO on gRPC
  with HTTP 501 (so no gateway gRPC test reaches it), omits NIXL push mode,
  and does not yet emit `kv_transfer_params` on ZMQ prefill ranks. As SMG's
  vLLM servicers do, a vLLM gRPC worker of any role (prefill, decode, encode,
  or regular) answers `InvalidArgument` to a set `kv_transfer_params_json`
  that is empty, not JSON, or JSON other than an object, or (when
  `kv_transfer_params_json` is unset) to a legacy `kv_transfer_params` pair
  with an empty `remote_host` or a `remote_port` outside 1–65535, before the
  encode branch, rendezvous checks, fault hooks, or engine see the request;
  a set `kv_transfer_params_json` takes precedence over the legacy field
  without falling back, and field types inside a valid JSON object are not
  checked.

No KV moves between the two: the decode side has the prompt. One process
gives the role to its HTTP workers alone or to its gRPC workers and ZMQ ranks
together (an HTTP worker `i` and a gRPC worker `i` would bind the same
bootstrap port; the ZMQ ranks bind after the gRPC workers); the encode role
is the vLLM and the TokenSpeed gRPC wires'.

Every gRPC worker advertises the pairing protocol its environment names
(`SMG_PAIRING_PROTOCOL`) as `pairing_protocol`, as the engine servicers do:
a prefill and a decode that name the same one pair; name different ones for
the two to see the gateway refuse the pair.

In realistic mode (`--engine realistic`) a prefill worker, on HTTP, gRPC, or
ZMQ, honors the [fault hooks](#fault-hooks) as any request: the stall, a status
before admission (`fail?status=S`, counted under `failed_total`), and on HTTP
and gRPC the admission delay and rate (ZMQ uses `--zmq-add-delay-ms`; `pause`
freezes the passes, which the prompt side never takes without
`--prefill-engine true`). With no output to cut after, an armed cut
(`after_tokens=K`) fires as its status at once, and `finish=error` ends the
prompt side with `error` whatever the status (a 500 on `/v1/messages`, which
has no `error` stop reason); both count under `cut_total`, as on any worker.
On ZMQ, a status fault (with or without `after_tokens`, unless `finish=error`
is set) is a pre-engine refusal on both `--prefill-engine false` and
`--prefill-engine true`, so its `Error` batch always carries
`finished_requests` and leaves no engine record or cached block; `finish=error`
wins over a status and follows `include_finished_set` on both modes (and on
`--prefill-engine true` runs the prompt on the engine first, keeping scheduling
events and `scheduler_stats`, omitting `prefill_stats`, and leaving an internal
`Engine::abort` as `Abort` without counting `cut_total`). On ZMQ, `failed_total`
and `cut_total` move only when the rank's output writer pushes the terminal
batch, so a frontend `Abort` during `stall_ms`, `--zmq-add-delay-ms`, or before
a queued `--zmq-step-ms` step (or an `engine-dead` during `stall_ms`,
`--zmq-add-delay-ms`, or observed by the writer before taking that step) cancels
silently with no output and neither count (`stalled_total` counts when the fault
is taken). The engine itself never runs the prompt: nothing is admitted and no
record is left. A gRPC worker or ZMQ rank under `--prefill-engine true` is the
exception: its engine admits and records the prompt and prefills it in its
passes (once the prompt passes the pre-engine checks and any stall, and on gRPC
after `admit`), so `pause` holds the prompt side's completion until `resume`.

## Long prompts

A gRPC worker decodes and encodes messages of any size by default, as the
engine servicers do. `--grpc-max-message-bytes <n>` sets a limit; tonic's own
default, 4 MiB, refused the `Generate` of a million-token prompt (its ids
alone are about 2 MB as varints, and a gateway that sends the prompt text
alongside adds the text's bytes on top). What bounds a long prompt end to end
on the gateway's gRPC path: the gateway's HTTP body limit
(`--max-payload-size`, 512 MiB by default), the context length the worker
advertises (`--context-length`), and the worker's decode limit. The gateway
sends `Generate` with no size limit of its own and decodes each response
message up to tonic's 4 MiB default, which a streamed chunk never approaches.

Where `--media-tokens-per-item` is set, an HTTP worker takes a body of any
size on its generate routes (`/v1/chat/completions`, `/v1/completions`,
`/generate`, `/v1/messages`): a chat with inline media passes axum's 2 MiB
default, which the other routes that read a body keep. Unset, the generate
routes keep it too: a larger body reads 413.

## Scripted output

What the model says can be stated ahead of the request, on every wire (HTTP,
gRPC, ZMQ), ahead of either engine mode (a paused gRPC worker holds it until
the resume: see `pause` under the fault hooks). Two sources feed one store:

- `--script PATH`: a JSONL of answers keyed by the prompt's token ids, for
  recorded corpora and bisects. One answer per line:

  ```json
  {"input_ids": [151644, 872, 198], "output_ids": [9707, 11, 1879], "output_text": ["Hello", ",", " world"],
   "finish_reason": "stop", "matched_stop": 151645, "cached_tokens": 0, "prompt_tokens": 3,
   "logprobs": [-0.1, -0.2, -0.3], "stall_ms": 0, "delay_ms": 0, "chunk_tokens": 1}
  ```

  `key` may stand in for `input_ids`: `<len>:<fold>`, the prompt's length and
  the FNV-style fold of its ids (`h = (h * 1099511628211) ^ id` over a `u64`
  from 0, wrapping). Everything but one of `output_ids` / `output_text` is
  optional: `finish_reason` defaults to `stop` (to `error` on a line that
  states a `status`, whose `code` is the number of a gRPC failure, 1 to 16:
  a line whose call ends well states none); `matched_stop` is a token id
  or a string; `prompt_tokens` defaults to the request's own count;
  `logprobs` holds the sampled token's logprob per output token and is sent
  when the request asks for logprobs; `token_id_logprobs` holds the logprob
  of each token id a scoring request asks for (`token_ids_logprob` on the
  SGLang wire), in the request's order, on an answer of no tokens
  (`"output_text": ""`), for a request that asks for logprobs, as the engine
  computes the row only then; `stall_ms` holds the call that long before
  it is answered (its first frame comes behind the hold, with the head of
  the response on the gRPC and HTTP wires, and so does the `status` of a
  line that states one; a call of several choices is held for the longest
  of its answers); `delay_ms` is the pause before every frame but the
  first; `chunk_tokens` the tokens per frame (1 by default).

  An optional `error` object (`{"code": "<non-empty string>", "message":
  "<string>", "retryable": <bool>}`) may also stand in place of `output_ids`
  and `output_text` (or beside them): `message` defaults to `"injected"`,
  `retryable` defaults to `false`, and omitted/`null` `finish_reason` defaults
  to `"error"` (a non-object, unknown key, wrong type, empty `code`, or any
  `finish_reason` other than `"error"` is refused). On the ZMQ vLLM wire,
  `error` attaches vLLM's structured `RequestError` map to the final `Error`
  frame only (never on earlier frames, and never when a request's `max_tokens`
  cut turns `finish_reason` into `length`, which drops the cause); scripted
  ZMQ answers still govern `finished_requests` by the client's
  `include_finished_set` flag (always set for `abort`), whereas real vLLM's
  pre-scheduler refusals always name the request in `finished_requests`. HTTP
  and gRPC workers accept and ignore `error` (just as ZMQ and HTTP ignore
  `status`): for a token-less `{"error": ...}` answer, HTTP returns empty
  text/ids with `finish_reason: "error"` and `completion_tokens: 0` on
  `/v1/completions`, `/v1/chat/completions`, and `/generate` (and 500 on
  `/v1/messages`, as for any `error` finish), and gRPC returns a single
  `Complete` frame with `output_ids: []`, `finish_reason: "error"`, and
  `completion_tokens: 0`.

  Interaction of existing script fields with `"error"` (scripts without
  `"error"` are unchanged):

  | Field | Beside `"error"` | Behavior |
  |---|---|---|
  | `status` | Refused | `"status and error exclude each other"` (`status` is gRPC; `error` is ZMQ) |
  | `matched_stop` | Refused | `"matched_stop and error exclude each other"` |
  | `token_id_logprobs` | Refused | `"token_id_logprobs and error exclude each other"` |
  | `recorded` | Refused | `"recorded and error exclude each other"` |
  | `logprobs` | Allowed | Sent on every token's frame when the request asks for logprobs, including the last frame's tokens alongside `Error` and the cause; empty/omitted on token-less errors |
  | `chunks` | Allowed | Splits output tokens across frames when the sizes sum to the output count (all-zero `chunks` emit empty frames only on token-less errors; beside output tokens they fall back to `chunk_tokens`); the last frame carries the last chunk's tokens (if any) together with `Error` and the cause, and earlier frames keep `error: null` |
  | `chunk_tokens` | Allowed | Groups output tokens into frames of `chunk_tokens` when `chunks` does not apply; the last frame carries its own tokens together with `Error` and the cause, and earlier frames keep `error: null` |
  | `stall_ms` | Allowed | Holds this request's forwarder task before pushing its first (or only) batch; other requests on the rank continue |
  | `delay_ms` | Allowed | Waits inside this request's forwarder task before every frame after the first |
  | `cached_tokens` | Allowed | Reported in `prefill_stats` on the first frame when output tokens are present; omitted with `prefill_stats` on token-less errors |
  | `prompt_tokens` | Allowed | Overrides prompt length in `prefill_stats` when output tokens are present; omitted with `prefill_stats` on token-less errors |
  | `completion_tokens` | Allowed | No effect on the ZMQ wire (stored for HTTP and gRPC only) |
- `POST /admin/script/{worker}` on the admin API, with one such answer or an
  array of them: the answers the worker's next requests get, in order
  (`all`: whichever worker gets the request). An answer with a `key` or
  `input_ids` is filed under its prompt for every worker instead. An answer
  with a `prompt_contains` text is filed for the first request whose prompt
  holds the text, served once, whatever order the requests arrive in: what
  a test states when its requests run concurrently, or when the gateway
  picks the worker. A post is one JSON body of at most 2 MiB (the HTTP
  framework's default; this crate sets none): a larger one reads 413 and
  queues nothing. `GET /admin/script/{worker}` reads `queued`, `marked`
  (the answers filed under a text), `hits`, `misses` and the `keyed` count;
  `DELETE` drops the queue and the answers filed under a text; a name no
  worker of the process has is a 404 for a request that is otherwise
  valid. This is the form a test wants: it states the model's answer right
  before it sends the request, no tokenizer prediction needed.

For a request a worker looks in this order: its own queue, the shared queue,
the answers filed under a text its prompt holds (its own, then the shared
ones), the keyed answers under its prompt's key. Nothing found is a miss,
counted per worker, and the request goes to the canned or realistic engine as
if no script existed (a gRPC worker fails it instead once a recording is
loaded: [Recording an engine](#recording-an-engine)). A scripted answer is served by the wire, not by the
engine simulator: no engine load, no KV events, no request record (a canned
worker, which runs no engine, still reports an open one as running). A gRPC worker
keeps what its newest eight scripted calls asked (the request id, the prompt
ids, the choices as the request names them, the token limit, the stream flag,
the top logprobs asked, the ids to score, and the `traceparent` of its metadata
where the call carried one), and a test in the same process
reads them with `mock_worker::script::asked`. The prompt's text
is what an HTTP worker was sent (the Messages request's top-level `system`,
a string or text blocks, read ahead of the messages; a message's string
content or the `text` of its parts; a prompt string or the strings of a
prompt array); a gRPC worker
reads the rendered text the gateway sends beside the ids (`original_text`)
and decodes the ids with its `--tokenizer` only when that is empty, as a ZMQ
worker always does. Either reads the prompt only while answers filed under a
text wait for it, and a prompt it cannot read then fails the request with
the reason, the filed answers left where they are.

Per wire: a gRPC worker streams `chunk_tokens` ids per `Chunk` (the cuts of
`chunks` where the answer states them; cuts that hold none of an output,
an empty list among them, stream a `Chunk` of no ids each and leave the
output to the `Complete`) and ends with the `Complete`
(`output_ids`, `finish_reason`, `matched_stop`, `cached_tokens`,
`output_logprobs` when `return_logprob` is set), or with the `status` of an
answer that states one; a ZMQ rank pushes one `EngineCoreOutputs` batch per
frame, the prompt's prefill stats on the first (none on an answer of no tokens
that finishes with `abort` or `error`), the finish reason and `stop_reason` on
the last; an HTTP worker
answers `/v1/chat/completions`, `/v1/completions`, `/generate` and `/v1/messages` with the
`output_text` pieces (on chat and text completions: on chat, one leading role
chunk per choice `0..n` carrying `delta: {"role": "assistant", "content": ""}`,
`logprobs: null`, and `finish_reason: null`, then one SSE frame per
`chunk_tokens` pieces without `role`, the finish frame with `matched_stop`, under
`stream_options.include_usage` a usage chunk of its own, then `[DONE]`, or one
JSON body; on `/generate`: the native shape — `text`, `output_ids`,
`meta_info`, one object or a JSON array for several choices, streamed as one
SSE frame per `chunk_tokens` pieces carrying the cumulative `text` so far, the
frame's `output_ids` when the answer holds one id per piece, `finish_reason:
null` and running `completion_tokens` (never exceeding the final count), then a
last frame with `output_ids: []` when the text frames carried the ids or all of
the answer's `output_ids` otherwise (so a streamed client gets every id the
buffered body returns, once), `finish_reason`, final counts, `e2e_latency` and
any `matched_stop`, then `[DONE]`, with no usage chunk and no output logprob
keys (`meta_info.input_token_logprobs` follows `return_logprob` as on canned
and realistic `/generate`), and
top-level `index` plus `meta_info.id` `<id>-<index>` when streaming several
choices; on `/v1/messages`
the pieces are
`content_block_delta` events between `message_start` and `message_stop`, the
`message_delta` carrying the stop reason, a text stop as `stop_sequence` (a
token-id stop is none) and the output usage, with no usage chunk and no
`[DONE]`; a scripted or armed `error` finish answers a 500 there, as the
Messages shape has no `error` stop reason, and the gateway retries a 500 on
another worker, so a scripted error on this route takes the next queued
answer with it, while the completion routes and `/generate` pass a scripted
`error` through as a 200 with its finish reason) and keys its prompt on its
synthetic ids, one per whitespace word of the prompt text
(`http::synth_token_ids`) and `--media-tokens-per-item` for each media part
where it stands (on `/generate`, a flat `input_ids` list of 32-bit IDs stands
ahead of `text`; a batch of lists is never answered from a script — refused
with 412 taking nothing whenever an answer could be taken for that worker now
without an ask, excluding a recorder's ask-named lines, or the worker runs the
realistic engine, and answered canned otherwise). An answer
without `output_ids` is encoded on the token wires with the worker's
`--tokenizer`, which must then name local tokenizer files (a directory with
`tokenizer.json`, or the file): the mock never fetches a tokenizer, and an
answer it cannot encode (no such files, or per-piece `logprobs` that do not
align with the encoded ids) fails the request with the reason instead of a
canned answer; a text that encodes to no ids is played on a token wire as an
empty text is (no tokens, and a count of 0 unless the answer states one); an
answer without `output_text` has no frames on the HTTP wire. When
a request's token limit cuts a scripted answer, the cut keeps the first `limit`
output tokens (the ids, or the pieces of an answer without ids); `output_text`
and `logprobs` are cut with them when they hold one entry per token and dropped
otherwise. Because an HTTP worker carries no tokenizer, a limit above 0 that
cuts an answer with `output_ids` whose non-empty `output_text` is not one piece
per id is refused
on the HTTP wire with 412 and the reason (the answers taken for the refused
request are spent; give one piece per id to have the text cut); on routes that
accept a limit of 0 (`/v1/completions` with `echo: true`, `/generate`,
`/v1/messages`), a limit of 0 answers no text.

A worker that stalls is scripted with the same fields:

| The worker | The answer states |
|------------|-------------------|
| answers late: nothing of the call for M ms, then the answer | `"stall_ms": M` |
| holds a gRPC call M ms and fails it | `"stall_ms": M` and a `status` |
| goes silent for M ms between two frames | `chunks` of two cuts and `"delay_ms": M` |
| sends a long run of one token in one frame | `output_ids` of N copies and `"chunk_tokens": N` |

A `stall_ms` longer than the caller waits is a worker that never answers.
A prefill worker answers ahead of the script, so its line's `stall_ms` is not
read: hold a gRPC or HTTP prefill side with the `fail` hook's `stall_ms`
(realistic mode) or `--gen-ms` (canned mode); a ZMQ prefill rank takes
neither: it answers at once, or under `--prefill-engine true` once its engine
has prefilled the prompt (`pause` holds it).

```bash
cargo run --release -p mock-worker -- \
  --grpc-base-port 19000 --grpc-count 1 --http-base-port 9000 --http-count 1 \
  --admin-port 9100 --model m --script answers.jsonl
curl -s -X POST localhost:9100/admin/script/grpc:19000 -H 'content-type: application/json' \
  -d '{"output_ids": [9707, 11, 1879], "finish_reason": "stop", "logprobs": [-0.1, -0.2, -0.3]}'
```

### Recording an engine

A gRPC worker can stand between a gateway and a real engine and write down
what the engine says; the file replays later with no engine behind it.

- `--record-upstream URL --record PATH` (a pair): the gRPC workers of the
  process run no engine of their own. Every call that reaches one, of any
  service and method, goes to the engine at `URL` as the messages and the
  metadata it came in, and the engine's answer comes back as the messages it
  sent, with the trailers of a call that ended well behind the last. A
  request message the recorder cannot read (one over
  `--grpc-max-message-bytes`) ends the request it hands on (a call of these
  wires holds one request message, so the engine is handed none), and the
  caller reads the status of that message, as a worker answers it itself. A
  call the transport ends with an error, ahead of the engine's headers or
  behind them, keeps the code a caller of the engine reads (`UNAVAILABLE`
  for an engine the recorder cannot reach, the code of its reason for a
  stream the engine reset) and names `the recorder's upstream` ahead of the
  reason; every other status passes as it is: one the engine sent, one the
  client makes of an answer that ended with no gRPC status, and one it
  makes of an answer it cannot read: a message over
  `--grpc-max-message-bytes` (`OUT_OF_RANGE`), one cut short or with a
  compressed flag it cannot follow (`INTERNAL`), an encoding it does not
  take (`UNIMPLEMENTED`).
  The recorder never fails a call for its own files: a write that fails
  is logged and the call goes on, and one that fails part way leaves a part
  of a line, which `--script` refuses with its line number. The recorder
  holds the bytes of a request until its call is over and sets no bound of
  its own on the size of its two files. A recorder that cannot start (an
  address that does not parse or names no scheme, a file that cannot be
  opened) ends the process at its start, as a capture file does: `URL` is
  `http://HOST:PORT` or `grpc://HOST:PORT`, and a bare `HOST:PORT` is
  refused before a file is made. Each `Generate`
  exchange of a scheduler wire (vLLM, TokenSpeed, SGLang) is appended to
  `PATH` when the call is over, one line for each choice the request asked
  (a call that failed or was let go early keeps a line for each all the
  same, so the calls of one key hold the same count of lines; a call whose
  request the recorder did not hand on, the engine not reached or the
  request message not read, writes none, as do one the transport ends with
  an error (what the engine would have answered is not known; a stream
  reset with `NO_ERROR` behind the engine's headers reads as an answer
  that ended with no gRPC status and keeps its line) and one whose request
  does not read as a request of its wire: a replay holds nothing of such a
  call, and where its request reaches the script it finds what other
  calls of its key left, or nothing), as lines
  `--script` reads: `input_ids` (for a request of the SGLang wire's
  prepared-input path that has its control and a layout bound to it, as
  a decode worker reads them, the prompt ids of that layout), `output_ids`
  (`"output_text": ""` for an answer of no tokens), `chunks` (the tokens of
  each frame in turn, as the engine cut a streamed answer; a frame may hold
  none, and where no frame held a token the output is the one of the
  completion: its cuts hold none of it, an empty list for a streamed call
  answered by its completion alone), `finish_reason`
  (`error` where the call ended with a status ahead of the choice's
  completion, `abort` when the caller let go ahead of it), `matched_stop`,
  `prompt_tokens`, `cached_tokens` (where no completion came, the two the
  choice's last frame stated), `completion_tokens` (the engine's
  count: one more than the output where it took a matched stop token off),
  `logprobs`, `token_id_logprobs` (on the SGLang wire, the one scores row
  of a completion where it scores the token ids the request asked),
  `status` (`{"code", "message", "trailers"}`, the gRPC status
  the call ended with, on each of its lines, with the trailers named
  `smg-...` by which a worker says what kind of failure it reports),
  and under `recorded` the facts of the exchange: the `wire`, the choice's
  `index`, what the request `asked` beyond its prompt, the fold of that
  (`variant`) and the count of output ids its completion carried
  (`complete_ids`, null where no completion came). The gRPC workers of the
  process keep the answers of
  `GetModelInfo` and `GetServerInfo` once each between them, as the bytes of
  the message in hex, in the info file: `PATH` with its extension replaced by
  `info.jsonl` (`session.jsonl` gives `session.info.jsonl`, and two records
  that differ only in their extension share one info file); an info answer
  whose line the file took nothing of is written by the next answer of its
  kind. A `GetTokenizer` fetch that ends well is kept there too, once a
  path, as one line: its chunks one behind the other, each behind its
  length, two bytes of the file for a byte of the bundle (a fetch of 2 MiB
  is a line of about 4 MiB). One fetch waits for the file at a time: a
  fetch that a status ended is not kept, and neither is one that begins
  while another waits, even where it alone ends well; the next fetch that
  begins with none waiting is kept. A fetch whose chunks sum above 200 MiB,
  what a gateway takes of a bundle at most, passes through and is not kept.
  The gRPC workers of the process share the file: with `--grpc-count` above
  one a path is kept once between them and one fetch waits at a time. A
  replay reads the first line of a path. Of a
  `GetServerInfo` answer the SGLang and TokenSpeed wires hand two free-form
  maps, the arguments the engine was started with and its scheduler's
  state, and a start argument may be a key: the info file keeps of each map
  the entries the gateway reads as labels and no other. A `PATH` holds one
  session: a later one appends to it, and a replay answers an info call
  with the first answer the file holds. Both files hold what the session
  carried (prompts, outputs, the engine's words in a status, the info
  answers), so a file the recorder creates is readable by its owner
  only, as a capture file is. A file that exists already keeps its mode and
  its owner, and a link is followed, as with a capture file: whoever made
  it chose who reads it, so a session that must stay private starts on a
  new path. What a request asked keeps a media reference
  as the fold of its modality and URL, never as the URL, a batch of the
  vLLM wire that states no hash as one item with no hash at its place, and
  pixels that
  state no hash as the identity the SGLang wire gives their batch (a fold
  of the tensor, eight bytes a step) under their modality; the
  engine's words in a status are kept as they came.
- `--script PATH` on such a file replays it. A recorded line is filed under
  its prompt and what its request asked (`<len>:<fold>/<ask>`): whether it
  streams, the limit, the count of choices, the sampling fields, the stops,
  the logprobs, the constraint and the media, and where the request states
  one, a further field that shapes the answer: `min_p`, the frequency,
  presence and repetition penalties, `min_new_tokens`, `ignore_eos`,
  `no_stop_trim`, `logit_bias` and the token ids it asks a score for, and on
  the vLLM wire `grammar_from_first_token` (with a constraint),
  `chat_template_kwargs_json` (as `chat_template_kwargs`, the value it
  parses to, so its spelling moves no key; text that does not parse keys as
  itself, under its own name), and `kv_transfer_params_refused` (set to `true`
  when entry validation refuses `kv_transfer_params_json` or legacy
  `kv_transfer_params`, so a recorded refusal does not share a replay key with
  a valid call), on the SGLang wire `require_reasoning` (with
  a constraint). A request that states none of these keeps the key it has
  on every wire. The
  lines of one key are served in turn, in file order, and from the first
  again; a frame carries the tokens of the recorded cut, and the completion
  the count the line states. On another wire than the line's
  `recorded.wire` that count is never below the output's ids: a wire whose
  stream a gateway counts frame by frame may state the last frame's tokens
  alone, where the completion of the other two carries the total. A
  recorded `status` ends the call, its trailers
  with it: the frames the call's lines hold go out first (a line whose
  finish reason is `error` is a choice the engine left open, sent without a
  completion, unless its `recorded.complete_ids` holds a count: that
  completion came and stated `error` itself, and one with that reason is
  sent), and a call that delivered nothing is answered with the
  status alone.
  Once a recorded line is held, a gRPC worker of the process fails a request
  that finds nothing with `INTERNAL` and the key it missed (and whether the
  prompt is recorded, asked otherwise) instead of going on to its engine: a
  recording is replayed whole, or the test learns what was not recorded. Where
  the prompt is recorded, asked otherwise, the worker's error log line says
  the status's words and then what the request asked, as a record file states
  it under `recorded.asked`, so the two read side by side; the line holds up
  to 2,048 bytes of the ask and, behind a longer one, the count of the bytes
  it leaves out; the status says no ask. A
  record file with no line beside its info file (what a session with no
  `Generate` call leaves) is such a recording: every request fails so. The
  HTTP and ZMQ workers do not read what a request asks, so no recorded line
  serves them. Through the admin API a keyed answer replaces what its key
  held, a recorded line too: a recording is loaded with `--script`.
- With the info file beside `PATH` (read beside a file that holds a recorded
  line or no line at all, never beside hand-written answers), a replay
  answers `GetModelInfo` and
  `GetServerInfo` with the recorded answers on the wire that recorded them,
  as this crate's proto reads and writes them (a field the proto does not
  know is not handed on; a
  `--tokenizer` path other than the `--model` path in place of the engine's
  own, while one equal to it reads as none stated), so
  that a gateway shapes its requests as it did in front of the engine. On
  another wire the worker's own model info carries the recorded fields that
  shape a request (the context length, the vocabulary size, the vision flag,
  the model type, the end tokens, the sampling defaults); the server info
  there stays the worker's own. While an info file is loaded the recorded
  answers stand: `supports_vision` set at the start (`--supports-vision`)
  or through the admin API is not read on any wire, and neither are the
  server arguments set there on the wire of the recording. A replay
  answers `GetTokenizer` with the recorded chunks where the info file holds
  a fetch of its wire, unless it was started with `--advertised-tokenizer-path`
  or a `--tokenizer` path other than the `--model` path: in those cases, and
  whenever no fetch is recorded, it streams `--tokenizer-bundle` if set, or
  returns `unimplemented` as on any mock. The fetches a replay answers share the
  one copy of the recorded bundle it keeps; each holds one chunk beside it
  at a time.
- One recording of text requests serves all three wires: the fields the
  wires state differently for one client request are brought to one form
  before the fold (a temperature left unstated reads 1.0, a `top_k` that is
  off reads 0, the seed is left out). The price: requests that differ only in
  their seed, or in stating a temperature of 1.0, share a key and are served
  in turn; so do requests that differ only in the special-token settings
  (the wires state them differently for one client request) or in a field
  that stands in no key: `logprob_start_len` and `custom_params` (two wires
  carry them), the adapter `lora_id` (one wire carries it), and every other
  field one wire alone carries but the three the key sentence above names:
  a request whose key one of those changes replays on the wire that
  recorded it.
  A media item that states neither a hash nor a reference is one constant
  in the key on the vLLM and TokenSpeed wires. A media item is keyed as its wire
  names it (a reference, a hash),
  so a request with media replays on the wire that recorded it; another
  wire finds its line only where it names every item by the same text.
- The limits of a recorded line. A status that arrives as the first item
  of a stream is written like a refusal of the call and replays as one: a
  line cannot tell the two apart. A completion whose own finish reason is
  `error`, in a call that also ended with a status, replays as every
  completion does: it holds every output id of its line, where the
  engine's own held as many as the line counts (`recorded.complete_ids`);
  the choices go out in the order of their index, each whole, so it may go
  out ahead of a frame of a later choice that the engine sent first; and
  where its line holds `token_id_logprobs`, the TokenSpeed wire, which
  hands the replay no ids to score, ends the call in `FAILED_PRECONDITION`
  as it does for every completed line with that row. A line whose
  finish reason is `abort` (the caller of the recording let go ahead of the
  completion) replays to a caller that stays as the frames the engine had
  sent and a completion with that reason, which the engine never sent. A
  line keeps the counts of its completion, not the ones each frame of a
  stream stated: a replayed frame states as its completion count the tokens
  sent so far, whatever the engine's frame stated.
  `logit_bias`
  is keyed by token id on the vLLM wire and by text on the other two; the
  fold reads an id as its plain decimal, so a key a client wrote otherwise
  (`007`) has another key on the vLLM wire than on the other two. The top
  alternatives of a position are not kept: a request that asks for them
  reads at a replay the ones the worker makes for any scripted answer. The
  scores of a request that also generates (a row for each output token) are
  not kept either: such a request replays without them.
- A replay states the tokenizer a gateway reads from its worker:
  `--tokenizer` names the model's tokenizer files. The info file keeps the
  tokenizer path the engine stated, a folder of the engine's host where the
  engine reads local files, and on the wire of the recording a replay
  started without `--tokenizer`, or with one equal to `--model`, hands that
  path to the gateway: a recording that leaves its host is replayed with a
  `--tokenizer` other than `--model`.

```bash
# record: gateway -> this worker -> the engine
cargo run --release -p mock-worker -- --grpc-base-port 19000 --grpc-count 1 \
  --grpc-wire vllm --record-upstream grpc://engine-host:50051 --record session.jsonl
# replay: gateway -> this worker, no engine
cargo run --release -p mock-worker -- --grpc-base-port 19000 --grpc-count 1 \
  --grpc-wire vllm --model m --tokenizer ./tokenizer-dir --script session.jsonl
```

## Capturing requests

`--capture PATH` appends every gRPC `Generate` request a worker receives to
`PATH`, one JSON object per line, so a test can check exactly what the gateway
put on the wire. Responses are unchanged, in canned and realistic mode alike.
HTTP and ZMQ workers do not capture.

```bash
cargo run --release -p mock-worker -- \
  --grpc-base-port 19000 --grpc-count 1 --model mock-model --capture generate.jsonl
```

Keys are the field names in
[`tokenspeed_scheduler.proto`](../grpc_client/proto/tokenspeed_scheduler.proto):

- `request_id`, `input_ids`, `original_text` and `stream`. The gateway sends a
  client `rid` as `request_id` (with a suffix under PD), so lines join to
  responses on it.
- Every `SamplingParams` scalar, and `logit_bias` as an object with sorted
  keys, so the same request always gives the same bytes. An optional the
  gateway left unset is `null`. A float is the shortest decimal that reads back
  as the same `f32`, so a request's `0.7` shows as `0.7`; NaN and infinities,
  which JSON cannot hold, are strings such as `"NaN"`.
- `constraint`: `{"kind": "regex" | "json_schema" | "ebnf_grammar" |
  "structural_tag", "value": <the string as sent>}`, or `null`.
- `return_logprob`, `logprob_start_len`, `top_logprobs_num` and
  `token_ids_logprob`.
- `has_custom_params`, `has_mm_inputs`, `has_encode_bootstrap_info`,
  `has_kv_bootstrap_info`, `has_data_parallel_rank` and
  `has_peer_prefix_hint`: those fields are recorded only as present or absent.

Each line is in the file before the worker sends the first frame of its
response, so killing the worker loses no line. A capture path that cannot be
opened fails at startup with exit code 2, before any worker starts. A new
capture file is readable by its owner only (mode 0o600); an existing file keeps
its mode.

## Scale-test rig (gateway CPU)

`scripts/scale_test.sh` launches an IGW gateway, starts a canned mock fleet,
REST-registers it, and samples the gateway PID's CPU + `/health` latency:

```bash
scripts/scale_test.sh --http 2000 --policy cache_aware --rps 500 --duration 30
scripts/scale_test.sh --grpc 1000 --policy least_load
```

## Policy A/B rig (no-GPU routing fidelity)

`scripts/sim_ab.sh` launches the gateway + a **realistic** mock fleet, drives the
same Poisson workload (`scripts/sim_load.py`, with a tunable shared-prefix
fraction) under each routing policy, and prints a side-by-side table of
TTFT / ITL / E2E / throughput:

```bash
# Full fidelity: gateway tokenizes (downloads gpt2) and routes on token ids,
# so both least_load and event-driven cache_aware engage.
scripts/sim_ab.sh --mode grpc --workers 8 --rps 120 --duration 30

# Offline-friendly: no tokenizer; drives least_load + latency + approximate cache_aware.
scripts/sim_ab.sh --mode http --workers 16 --policies "random least_load"
```

## Replaying a trace
The `replay` binary of this crate (`cargo run --release -p mock-worker --bin replay`)
replays a Mooncake-format trace (`{timestamp, input_length, output_length,
hash_ids}` per line, one `hash_id` per 512-token block) through the gateway and
scores routing quality end to end.

- Every `hash_id` becomes a deterministic text block (`--words-per-block`, 480
  words, about one token each), so rows that share ids share prompt prefixes
  after the gateway tokenizes them. Calibrate the knob against the real
  tokenizer once per model: replay a few hundred rows, fit
  `prompt_tokens = a + b * blocks` over the successful rows of `requests.csv`
  (`blocks = ceil(trace_input_length / 512)`; `a` is the chat template's
  overhead, `b` the tokens one block really produced), then set
  `--words-per-block` to `480 * 512 / b` so a block is 512 tokens again (a
  tokenizer with a ~150k vocabulary gives `b` near 481, i.e. 511 words).
- Requests are sent open-loop at `timestamp / --speedup` as streaming chat
  completions with `stream_options.include_usage`, recording TTFT, inter-token
  latencies (a thinking model's streamed `reasoning_content` counts as output
  for both, and separately as `reasoning_tokens` in the CSV), end-to-end
  latency, the serving worker (`system_fingerprint`, which the gateway sets
  from the worker's `weight_version` label), and the engine-reported
  `cached_tokens`.
- `--chat-template-kwargs '{"enable_thinking":false}'` sends the object as
  `chat_template_kwargs` in every request, the way to turn a model's default
  reasoning off without touching the trace.
- With `--admin <mock admin url>` each request is joined with the mock fleet's
  record of it (`GET /admin/requests`), adding the arrival-time oracle (the most
  cached tokens any worker held when it arrived) and the queue wait.
- `--connections pooled` (the default) reuses HTTP/1.1 keep-alive connections:
  fewer handshakes, and the TTFT percentiles stay comparable with every
  earlier run, but the client's pool can hand a request a connection whose
  previous response is still streaming, and that request then waits inside
  the client for the whole stream before the gateway reads it, which a TTFT
  column shows as one rare request per few tens of thousands (about one in
  thirty thousand streamed requests) taking a full stream's time on an
  otherwise idle gateway. `--connections fresh` is the opt-in for
  tail-sensitive runs (max TTFT, stall hunting): every request gets a
  connection of its own, closed by the server after the response
  (`Connection: close`, so the TIME_WAIT sits on the server's side and the
  replayer's ephemeral ports stay free at rate), at a measured cost of about
  +3 ms TTFT p50 and +75 ms p99 at 40 req/s of 4k-token streams. Either way
  the gateway's (and the admin API's) host name is resolved once at start and
  pinned, so no connection waits on a name lookup.

Output: `summary.json` (mean/p50/p90/p99 TTFT, per-request mean ITL (TPOT)
distribution, e2e latency, goodput at the SLO `--slo-ttft-ms` / `--slo-itl-ms`
(default 500 ms TTFT and 50 ms per-request mean ITL; a strict variant uses the
per-request p99), prefix reuse = cached / prompt tokens, oracle prefix reuse,
hit-over-oracle, per-worker request and uncached-token counts, balance,
`unstated_completion_token_requests`, `unstated_finish_reason_requests`,
`missing_done_requests`, `cached_above_prompt_requests`) and
`requests.csv` with one row per request (ending with `trace_row`, the 0-based
index in the trace file including `--skip`, while `row` stays the 0-based index
inside the replayed window used by `--warmup`).

In `requests.csv`, `tokens_seen` counts chunks with non-empty `delta.content`,
`reasoning_tokens` counts chunks with non-empty `delta.reasoning_content` or
`delta.reasoning` and no content, and `invisible_tokens` holds a positive stated
completion count when a stream finished with neither. `completion_tokens` holds
the last integer `usage.completion_tokens` the stream stated when no content or
reasoning chunk followed it (a `usage` block without the field states nothing;
a stated `0` beside shown output is written as `0` and the row stays `ok`), and
falls back to `tokens_seen + reasoning_tokens` otherwise. `summary.json` counts
the scored `ok` rows that used the fallback as
`unstated_completion_token_requests` (the `--warmup` rows are left out, as in
`invisible_token_requests`), and `replay` prints one notice on stderr with the
count over every `ok` row of `requests.csv` when that is above `0`.
Three additive `summary.json` counters track stream-shape and usage anomalies
across scored `ok` rows in the same way (leaving `--warmup` and non-`ok` rows
out, with one stderr notice per counter over every `ok` row of `requests.csv`
when above `0`; a single row may increment more than one counter):
`unstated_finish_reason_requests` (no chunk carried a non-null
`choices[0].finish_reason` of any JSON type), `missing_done_requests` (the
stream ended without a `data: [DONE]` payload; spaces around `[DONE]` are
ignored, as around a JSON payload, and a final `data: [DONE]` line not closed
by the blank line ending an SSE event is not seen because the reader drops an
unclosed final event, JSON or not), and `cached_above_prompt_requests` (the
stream stated a positive `prompt_tokens` and a `cached_tokens` strictly above
it, evaluated before any `--admin` `cached_tokens` fill-in; rows whose stream
stated no prompt count are not counted). None of the three
changes `status` or adds a `requests.csv` column, and the counts say nothing
about why a stream omitted a signal or stated that count.
`prompt_tokens` reads `usage.prompt_tokens` (positive 32-bit unsigned integers
only) and `cached_tokens` reads the first of
`usage.prompt_tokens_details.cached_tokens` and `usage.cached_tokens` that holds
a 32-bit unsigned integer (an explicit `0` replaces an earlier count, except
that a `usage` block stating `prompt_tokens: 0` changes neither count); a later
`usage` block that leaves a field out, or states something that is not such a
count, keeps the earlier value, and a stream that never stated such a count
gives `0`. With `--admin`, a `cached_tokens` of `0` takes the fleet record's
count when that is above `0`.

The `status` column takes, in precedence order, `send-error: ...`,
`http-<code>`, `stream-error: ...`, `sse-error[: ...]`, `finish-abort` /
`finish-error` / `finish-failed`, `no-tokens`, or `ok`.
A `data:` JSON frame with a non-null top-level `error` is an error frame: the
first one in a stream marks the row `sse-error` (with `: <code>` or `: <type>`
when the error object states a non-empty string). Otherwise, when the stream's
last non-null string `choices[0].finish_reason` is `abort`, `error`, or
`failed`, the row is marked `finish-abort`, `finish-error`, or `finish-failed`.
Both keep the observed columns, count the row in `errors`, and leave it out of
the `ok`-only figures, `t4.md`, `unstated_completion_token_requests`, and the
three stream-shape counters. An `ok` status does not say that the stream stated
a non-null `choices[0].finish_reason`, ended with `data: [DONE]`, stated a final
`usage.completion_tokens`, or kept `cached_tokens <= prompt_tokens`; read those
four `summary.json` counters instead.
The SSE stream reader accepts `\n`, `\r\n`, and bare `\r` line ends, joins a
frame's `data:` lines with a line feed (falling back to parsing each `data:`
line individually when the joined payload is not one JSON value), and ignores
non-`data:` lines. A final frame that no empty line closes is dropped. An SSE
line or assembled frame above 1 MiB (counted across a frame's trimmed `data:`
lines as each line's bytes plus one) stops reading that stream and marks the row
`stream-error: ...` while keeping observations seen before the overflow.

```bash
replay --trace mooncake_trace.jsonl --gateway http://127.0.0.1:31000 \
  --model mock-model --speedup 4 --limit 5000 --admin http://127.0.0.1:31002 --out out/
```

With `--gateway-log <file>` (the gateway run at `--log-level debug`) the
gateway's routing decisions are joined to the requests by request id (the
`x-request-id` header, which is the response id without its uuid tail) and
`t4.md` lists them per request: `phase, idx, worker, branch, prompt_tokens,
engine cached_tokens, implied overlap, agree`. The implied overlap is the
gateway's stated credit when its log carries one (`overlap_tokens=`,
`overlap_blocks=` or the tree path's `matched_ratio=`); otherwise `agree`
compares the branch's claim of an overlap (`event_hit`, `event_spill`) with
whether the engine served cached tokens. With `--admin`, both comparisons read
the engine's cached tokens less those it restored from the mock's shared KV
tier (the gateway's index sees the workers' own caches), while the table's
`engine cached_tokens` column shows them all. With `--admin` the summary also
carries `engine_truth_per_worker`, each engine's own account of the prompt,
cached and oracle tokens it served, and `fleet.csv` samples every worker's
load, cached blocks, preemptions and KV batches once a second for the whole
run. Both CSV files (`requests.csv` and `fleet.csv`) are plain comma-separated
rows without quoting: in a text cell, `,` is written as `;`, `\r` and `\n` as
a space, and `"` as `'`; in `t4.md`, `|` is written as `\|` (doubling any
preceding `\`) and line breaks as a space. When any cell of a file was altered,
`replay` prints the count for that file once on stderr.

The mock fleet it is meant for is `mock-worker --engine realistic --admin-port`
(the [Realistic engine](#realistic-engine) above; note the caveat that its timing
polynomials were validated against hardware only with prefix caching off).

`scripts/multiturn_trace.py` writes a synthetic trace in this format, shaped like
multi-turn chat or agent sessions: Poisson session arrivals, tenant system
prompts drawn by Zipf, and every turn of a session re-sending the conversation so
far with the previous answer and a new message appended (`--help` lists the
knobs). Its blocks are 64 tokens, not 512: replay it with `--words-per-block 64`
(about one token a word), and to calibrate against a real tokenizer as above,
count `blocks = trace_input_length / 64` and set `--words-per-block` to
`64 * 64 / b`.

```bash
python3 scripts/multiturn_trace.py --out trace.jsonl --duration-s 480 --sessions-per-s 10
replay --trace trace.jsonl --words-per-block 64 --max-output 200 --speedup 1 --limit 0 ...
```

### Comparing two runs (`fidelity`)

The `fidelity` binary (`cargo run --release -p mock-worker --bin fidelity`)
compares two `replay` output folders (`--reference <dir>` against
`--candidate <dir>`) by joining their `requests.csv` files on `row` (and
validating `trace_row`, `trace_ts_ms` and `trace_input_length` equality when
present so runs from different traces or `--skip` windows fail with exit `2`)
and printing one `RESULT metric=<name> value=<number> unit=<unit> noise=<number|na>`
line per measure on stdout (row counts, dropped rows, comparability warnings
and gate failures go to stderr):

```bash
fidelity --reference ref-out/ --candidate cand-out/ \
  --reference-repeat ref2-out/ \
  --max ttft_p50_rel_err=15 --max cached_tokens_mae_share=0.05
```

- **Timing** (unit `pct`, over joined rows with `status=ok` on both sides and
  non-empty cells): `ttft_p50_rel_err`, `ttft_p90_rel_err`, `ttft_p99_rel_err`,
  `ttft_mape`, `itl_mean_p50_rel_err`, `itl_mean_p90_rel_err`,
  `itl_mean_p99_rel_err`, `itl_mean_mape`, `latency_p50_rel_err`,
  `latency_p90_rel_err`, `latency_p99_rel_err`, `latency_mape`. Percentile
  relative errors keep their sign, `(cand - ref) / ref * 100` (positive:
  candidate is slower than reference; negative: faster); `*_mape` is the mean of
  absolute per-row percentage errors (printing `na` if any row pairs a zero
  reference timing with a non-zero candidate timing).
- **Cache** (unit `ratio`, over both-ok joined rows): `cached_tokens_mae_share`
  (mean `|cand - ref| / ref_prompt_tokens`) and `prefix_reuse_diff`
  (`|cand_reuse - ref_reuse|` over aggregate `sum(cached) / sum(prompt)`).
- **Mismatch** (unit `ratio`, `0` is full agreement): `prompt_tokens_mismatch`
  and `completion_tokens_mismatch` (share of both-ok joined rows with differing
  counts; `prompt_tokens=0` on an `ok` row counts as missing, and any prompt
  mismatch or missing count warns on stderr for both candidate and repeat
  because timing comparisons are then unsound), and `status_mismatch` (share of
  all joined rows disagreeing on `status == "ok"` vs failure).
- **Noise floor**: `--reference-repeat <dir>` runs the same measures between
  the reference and its repeat, scoping each measure to the exact rows that
  measure used on `--candidate` (printing `noise=na` for a measure if the
  repeat is missing, failed, or left empty any of those rows, or when omitted)
  and prints their absolute values as `noise=`. Every measure is zero at
  perfection, so a candidate with `|value| <= noise` is within run-to-run
  variance and not a real fidelity gap; investigate measures clearly above
  `noise`.
- **Exit codes**: `--max <metric>=<value>` (repeatable) bounds `|value|` and
  exits `1` after printing every `RESULT` line if any named measure exceeds its
  bound or is `na`. An unknown metric name, unreadable/malformed CSV, empty
  join, or mismatched `trace_row`/`trace_ts_ms`/`trace_input_length` across
  joined rows exits `2`.

### Long runs

For a run of hours, keep one gateway and one fleet up and start the replayer
window by window (`--skip` advancing by `--limit`, a `--label` per window,
`--admin` for the oracle join), driving the admin fault hooks on a cycle over
the workers in turn (lost batches, a publishing delay, a publisher restart, a
pause and resume, a cache reset) and sampling the gateway's `/metrics` once a
minute. The memory reading that matters is the gateway allocator's live bytes
at idle, hour over hour; its RSS shows how much the allocator keeps, not what
is live.

## Calibrating timing

The `calibrate` binary (`cargo run --release -p mock-worker --bin calibrate`)
measures an OpenAI-compatible streaming endpoint and writes a calibration JSON
that `mock-worker --engine realistic --timing fit:<path>` loads. For each
length in `--lengths`, it sends `--repeats` sequential streaming requests with
unique prompts (no prefix hit) and `max_tokens` set from `--answer-tokens`
(default `8`), recording the endpoint's reported uncached prompt tokens
(`prompt_tokens - cached_tokens` from `usage`, falling back to the requested
length with a stderr note when a stream carries no `usage`) and median TTFT into
`prefill_table_ms`, together with `prefill_answer_tokens`, the default decode
polynomial (and `--kv-capacity-tokens` when given). Asking for several
output tokens instead of one avoids measuring the slower first-token path some
engines take on single-token requests, while still timing only the first token
and draining each stream before starting the next. `--answer-tokens` accepts
any positive integer (for example `1` to reproduce single-token probing) and
refuses `0`. For a model whose first generated token is hidden (for example a
reasoning parser dropping an opening `<think>`), pass `--answer-tokens 1` or
`--chat-template-kwargs '{"enable_thinking":false}'`.

With `--decode-batches <B1,B2,...>` (at least two distinct integers in
`1..=4096`, requiring at least two distinct `--lengths`) and `--decode-tokens
<N>` (default `64`, minimum `4`; requires `--decode-batches`), `calibrate` also
measures the decode step time against batch size and writes
`decode_table_vs_batch_ms` (omitting `decode_fit_vs_utilisation_ms` when the
table is written; without `--decode-batches`, the decode sweep does not run and
output is unchanged). Point `--endpoint` directly at one idle engine: behind a
router over `N` workers, the `b` streams split across engines so each decodes
roughly `b / N` streams while the row is still labeled `b`, and a buffering
proxy that delivers a stream in a few large bursts yields a coarse estimate (a
single burst yields none). When a timed decode stream reports more than `1.1`
completion tokens per visible event, `calibrate` prints one stderr note per run
noting that the row assumes tokens are spread evenly over visible events, so
unevenly distributed hidden tokens can bias the estimate either way (for
example, a hidden reasoning prefix reads low, while hidden tokens inside the
visible span can read high). For each batch size `b`, `calibrate` runs up to
`--repeats` waves of `b` concurrent streaming requests with unique 16-word
prompts (no prefix hit) and `max_tokens` set to `--decode-tokens`, adding up to
`repeats * sum(decode_batches)` requests in total. For each decode stream, a
chunk carrying a visible event opens a timed burst `(time, visible_events)`.
Later chunks that are ready at once join it without waiting, and a chunk that
becomes ready after one scheduler yield joins it if less than 1 ms has passed
since the burst's stamp. Grouping is best effort: chunked frames from one server
write can still split into bursts microseconds apart, which shifts the estimate
when a burst at either end of the window splits (the prefill sweep reads
chunk by chunk with a fresh timestamp per chunk and no burst draining). Because
the reader stamps when it can take a chunk rather than when the chunk reached
the socket, time the client spends elsewhere (other streams of a large batch or
a busy host) counts as arrival time; over a window this shifts only the two
ends. Within each repeat, the overlap window is `[max(first_burst),
min(last_burst)]`; each stream requires at least two bursts inside that window
(and known `completion_tokens >= 2`) and computes its window mean
`(last_inside - first_inside) / (later_inside_events * completion_tokens /
total_visible_events)` (falling back to one token per visible event with a
stderr note when `usage` is absent). The repeat takes the median across streams,
and the batch takes the median across repeats — that median across repeats is
what absorbs a single slow pass (fewer than 3 repeats gives no such protection).
Because only burst-time differences on the same stream are used, constant client
or network delay cancels out. Any batch size above the endpoint's running limit
either fails the overlap check or fails a wave with an HTTP, timeout, or stream
error; in either case that batch size is left out with a stderr note stating the
cause (a failed wave drains its in-flight requests and skips remaining repeats
of that batch size, while keeping the prefill sweep and continuing to the next
batch size) rather than writing a point measured at lower concurrency. If fewer
than two batch sizes survive (or fewer than two distinct uncached prefill
lengths were measured), or if the fitted `decode_table_vs_batch_ms` falls
outside the calibration loader's bounds, `calibrate` still writes the file with
the prefill table and the default decode polynomial so it loads with `--timing
fit:`, then exits non-zero with a message naming the cause and stating that the
file holds no `decode_table_vs_batch_ms`. Before creating or modifying `--out`,
`calibrate` validates the full JSON through the calibration loader and, if the
loader rejects it, exits non-zero with the loader's error and writes nothing.

With `--batched-prefill-batches <K1,K2,...>` (at least two distinct integers in
`2..=4096`, requiring at least two distinct `--lengths`) and
`--batched-prefill-length <L>` (default `512`, minimum `1`; requires
`--batched-prefill-batches`), `calibrate` also measures batched prefill pass
time against total uncached tokens and writes `prefill_pass_ms` (without
`--batched-prefill-batches`, the sweep does not run and both the JSON and log
output are unchanged). Because an idle continuous-batching engine starts a pass
as soon as the first request arrives, each repeat sends one opener request first
(prompt length equal to the largest `--lengths` entry up to `1024` words, or the
smallest `--lengths` entry when every entry exceeds `1024`, with `max_tokens: 1`
so it finishes at the end of pass 1 and leaves no decode step in pass 2 on
either prefill-first or mixed-batch engines), waits a short lead-in (`20%` of
the opener's measured TTFT, clamped to `2..=15` ms; if the opener returns a
non-2xx status or finishes before the lead ends, no burst is sent), and launches
the `k` unique burst requests together so they queue and admit together on pass
2. Before running the listed burst sizes, `calibrate` measures a single-request
reference (`k = 1` of `--batched-prefill-length` words under the same opener
hold, `--repeats` times; never included in the fitted line or written to the
file) to obtain `ref_pass_ms`, checking that more than half of its repeats are
valid and that `ref_pass_ms >= 0.25 * T1` (where `T1` is the single-request TTFT
interpolated piecewise-linearly from `prefill_table_ms`, clamped at the ends);
if the reference fails, the batched sweep is abandoned, `prefill_pass_ms` is
omitted, the valid fallback file is written, and `calibrate` exits non-zero
naming the cause (transport error, opener too short or client launch stall,
`--batched-prefill-length` below `--lengths`, or opener failing to hold the
reference into its own pass / pass too short next to per-request overhead). For
each listed burst size `k`, the repeat's pass time is
`median(burst_first_token) - opener_first_token` (so constant network and
client delay cancels out) and its token count is the sum of the burst's
uncached tokens. A repeat is refused rather than fitted if any burst request
started at or after the opener completed (opener too short or client stall), if
`min(burst_first_token) - opener_first_token < 0.5 * ref_pass_ms` (burst shared
the opener's pass or raced ahead of it), if any burst request had zero uncached
tokens, or if the burst's first-token spread `max - min` exceeds
`0.5 * ref_pass_ms` (a split across passes — including a single straggler — due
to `max_batched_tokens`, `max_running`, or queuing); a burst size is kept only
when more than half of its repeats are valid, and a wave error drains any
already-dispatched burst and skips remaining repeats for that `k` with a stderr
note. If fewer than two distinct burst sizes survive, fewer than two distinct
uncached prefill lengths were measured, the fitted line falls over the swept
token range by more than `1e-9` of the mean pass time, or the fitted
`prefill_pass_ms` falls outside the calibration loader's bounds, `calibrate`
still writes the file without `prefill_pass_ms` so it loads with `--timing
fit:`, then exits non-zero naming the cause. Limits: synchronous
fair/round-robin chunking that finishes all `k` requests together on a later
pass, a shared proxy stall, or a router splitting requests across multiple
workers cannot be detected from client timestamps alone — point `--endpoint`
directly at one idle engine, keep the opener's tokenized prompt within one
engine pass, and size the bursts so the total tokenized prompt size across all
`k` requests (including the unique marker word and chat-template overhead, with
headroom) fits within `max_batched_tokens`. Because the opener uses
`max_tokens: 1`, on an engine that is slow to send the first token of a
single-token answer, every pass time reads low by that delay — shifting the
fitted `intercept_ms` down by the same amount (leaving `ms_per_token`
unaffected) and shrinking the reference-derived bounds.

```bash
target/release/calibrate --endpoint http://127.0.0.1:9000 --model mock-model \
  --lengths 128,512,1024,4096 --decode-batches 1,2,4,8 --decode-tokens 64 \
  --batched-prefill-batches 2,4,8 --batched-prefill-length 512 \
  --repeats 3 --out /tmp/calibration.json
target/release/mock-worker --engine realistic --http-base-port 9001 --http-count 1 \
  --timing fit:/tmp/calibration.json
```
