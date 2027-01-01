# smg-rl

RL control plane for the Shepherd Model Gateway. Enabled with `--enable-rl`.

| Route | Purpose |
|---|---|
| `GET /v1/rl/workers` | list workers with engine, topology, health, weight version, capabilities |
| `GET /v1/rl/workers/{id}` | one worker |
| `GET\|POST /v1/rl/workers/{id}/engine/{path}` | proxy one engine-native route to one worker |
| `GET\|POST /v1/rl/engine/{path}?selector=...` | the same call fanned out to every matching worker |

Response bodies are the `openai_protocol::rl` types (`RlWorkersResponse`,
`RlWorkerEntry`, `RlCallOutcome`, `RlFanoutResponse`), registered in
`clients/openapi-gen` so the generated SDKs carry them. `GET /v1/rl/workers`
reports `protocol_version` (currently 1), bumped only for incompatible changes.

## Control endpoints

Control calls go to a worker's **control endpoint**, not necessarily its data
transport. An HTTP worker is controlled through itself; an `rl.control_url`
label on an HTTP worker is ignored. A gRPC or ZMQ worker needs the
`rl.control_url` label: TokenSpeed engines advertise it in server
info (SMG's discovery turns it into the label), and any worker can be given one
at `POST /workers` or through the worker update route. The engine advertises
the URL only for a concrete `--rl-control-host`: a wildcard bind (`0.0.0.0`,
`::`) is not advertised, and the default loopback is right only when SMG runs
on the same machine. A wildcard host in an operator-supplied label is replaced
by the worker's own host. The
worker's `api_key` is sent as the bearer to the control endpoint. The label is
trusted: whatever host `rl.control_url` names receives the worker's `api_key`
as a bearer, so only engines and operators you trust may set it.

A TokenSpeed engine on the gateway's direct ZMQ lane needs no label: without
one, its engine connection carries the engine's POST control routes as
control calls named after them (`pause_generation`,
`update_weights_from_distributed`, ...), the route's JSON body (an object, or
none) as the call's argument, on every rank the worker drives. The answer
keeps the route's shape: `{"success", "message"}` with 200 when every rank
succeeded, 400 with the failing ranks' words otherwise. GET routes and routes
below one path segment have no call. `sleep` with a query `level` has no call
either (answered `no_control_endpoint`, HTTP 422) because a control call
carries no query. Discovery reports such a worker with
`control_url: null` and `engine_control_calls: true`; a label, when set, wins.
An engine whose handshake declares no control reply (its wire carries generate
and abort only) is reported with `engine_control_calls: false` once connected,
and a call on it answers `no_control_endpoint` (HTTP 422) naming the reason.

A worker with no control endpoint is reported in `failed[]` as
`no_control_endpoint` (HTTP 422 on the per-worker route), so a fan-out over
such a fleet answers 207 and `smg.rl.RL.fanout` raises `FanoutError` unless
`allow_partial=True`.

Capabilities come from the `rl.*` labels when an engine (or operator) supplies
them (`"source": "label"`), else from the built-in table (`"source": "static"`).

Flags: `--enable-rl`, `--rl-control-timeout-secs` (600), `--rl-fanout-concurrency` (32).
Recommended RL launch profile: `--enable-rl --disable-health-check --disable-circuit-breaker --request-timeout-secs 14400`.
TokenSpeed rollout engines: `python3 -m smg_grpc_servicer.tokenspeed --model … --port 30000 --rl-control-host <reachable> --rl-control-port 30400 [--rl-control-api-key …]`, registered as `grpc://host:30000`. TokenSpeed refits are trainer-driven over NCCL (`init_weights_update_group` → `update_weights_from_distributed` → `destroy_weights_update_group`, each proxied per worker through `/v1/rl`). Discovery reports the other loads an engine accepts from its `rl.update_from` advertisement (current TokenSpeed nightlies: `disk,distributed,mooncake`; a build that advertises nothing falls back to `distributed` only), and the engine answers HTTP 501 for a load it does not implement. The proxy sends each worker's own `api_key` as the bearer to its control app: a startup or discovered worker inherits the gateway's `--api-key` as that key, so set the engine's control key per worker through `PATCH /workers/{id}` (`api_key`), or register it with the key.

## Python client

```python
from smg.rl import RL, paused
rl = RL("http://smg:30000")                     # api_key="..." if control-plane auth is on
for w in rl.workers():
    print(w.id, w.engine, w.tp_size, w.health, w.weight_version)
rl.call(w.id, "server_info", method="GET")
with paused(rl, "engine=sglang"):               # pause_generation ... continue_generation
    rl.fanout("update_weights_from_disk", {"model_path": "/ckpt/42", "weight_version": "42"},
              selector="engine=sglang")
```

`paused` always resumes: a pause that failed on some engines, or a refit that
failed, still gets `continue_generation` so nothing stays paused. SGLang's
`pause_generation` and `continue_generation` require a JSON body; `paused`
sends `{}`, and so must direct `fanout` calls (a bodyless POST returns 400).

`fanout` raises `FanoutError` (with `.result.failed`) unless `allow_partial=True`.
Keep the client connected for the whole call: the gateway cancels outstanding
engine calls when the caller disconnects.

## Metrics

- `smg_rl_control_calls_total{op,result}` and `smg_rl_control_call_duration_seconds{op}`: per-worker RL control calls.
- `smg_rl_fanout_total{result}` and `smg_rl_fanout_duration_seconds`: RL fan-out requests.
- `smg_rl_cache_cleanup_failures_total`: gateway or remote controller prefix-cache cleanup failures after dispatched cache-clearing RL calls (`flush_cache`, `update_weights_*`, `release_memory_occupation`, `sleep`, and `reset_prefix_cache`, including timed-out, failed-after-connect, or cancelled in-flight calls; logged as warnings naming the affected workers while keeping the engine's RL response verbatim).
