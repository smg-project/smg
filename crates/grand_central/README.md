# Grand Central

Grand Central chooses the worker that serves each request. You write the rules in a *policy spec*, a YAML or JSON document. The same Rust library runs inside a host process and behind a standalone gRPC service.

## Try it

Run one decision from a checkout. It needs no running service.

```sh
cargo test -p smg-grand-central --locked --lib the_pick_orders_targets_best_first_and_names_the_survivors
```

The test asks for a worker among three, with five, one and three requests in flight. It checks that the worker with one request comes first.

This policy spec describes the profile the test runs:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-tried]
    score: [least-requests]
    pick: best
```

A *profile* is one way to choose a worker. A *binding* says which models use a profile. This spec has no bindings, so every model uses its one profile.

## How a decision works

A profile runs three steps over the workers that serve the request's model.

1. **Filter.** Each filter drops workers that should not take the request. A *hard* filter may drop every worker. A *soft* filter steps aside when it would drop the last ones.
2. **Score.** Each scorer rates the workers that are left from 0 to 1. Above, `least-requests` rates the worker with the fewest requests in flight highest.
3. **Pick.** One picker chooses from the scores. A pick names the chosen worker and up to three alternates, best first.

A decision that finds no worker is a *shed*: a refusal that names its reason and a stage or constraint. As a rule it names the one that stopped the decision; a pair's shed can name another. By default a single profile first tries again with the overload veto lifted, then with liveness doubts lifted. See [Decisions and refusals](docs/guarantees.md#decisions-and-refusals).

A profile can weigh one scorer over another:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - least-load: { weight: 3 }
      - least-requests
    pick: best
```

The combined score is the weighted average of the scorers. A bare name has weight 1, so `least-load` counts for three quarters here.

## Built-in stages

A *stage* is one filter, scorer or picker. The [stages page](docs/stages.md) has each stage's rules, defaults and limits.

### Filters

<!-- filters: begin -->
| Name | What it keeps | Parameters |
|---|---|---|
| `healthy` | Hard. Ready workers that no drain, breaker, stall or veto holds back. | None |
| `not-overloaded` | Hard. Workers that are not overloaded. | None |
| `has-capacity` | Hard. Workers with a free prefill admission slot. | None |
| `has-room` | Soft. Workers with room in the decode window, or under a rule the spec writes. | `used`, `capacity`, `headroom` |
| `not-tried` | Soft. Workers that no earlier attempt tried and the host does not exclude. | None |
<!-- filters: end -->

### Scorers

<!-- scorers: begin -->
| Name | What it favors | Parameters beside `weight` |
|---|---|---|
| `least-load` | The shortest estimated wait, from load reports and requests in flight. | `kv_pressure_weight`, `mean_prefill_tokens`, `default_throughput` |
| `least-requests` | The fewest requests in flight. | None |
| `fewest-sessions` | The fewest sessions with a request in flight. | None |
| `session-affinity` | The worker the request's session is pinned to. | None |
| `prefix-affinity` | The deepest holders of the prompt's prefix, within its spill and pressure rules. Under `decay`, a backlog takes from a holder's depth. Under `temperature`, holders drawn by depth. | `threshold`, `decay`, `temperature`, `source`, `spill` |
| `kv-pressure` | No worker. It sets the KV pressure limits that the affinity stages read. | `spread`, `ceiling` |
| `warmup-slice` | Young or thin-cache workers, for a share of the cache misses. Some single requests warm nobody: see [`warmup-slice`](docs/stages.md#warmup-slice). | `secs`, `share`, `blocks`, `thin_ratio`, `divert_every`, `miss_share` |
| `bucket` | The worker that owns the prompt's size range, at prefill. | `abs_threshold`, `rel_threshold`, `adjust_interval_s` |
| `consistent-hash` | The routing key's owner on a hash ring, then its successors. | `prefix_tokens`, `bounded_load` |
| `resident-work` | The least resident work. | `request_tokens` |
| `least-cost` | Workers within a margin of the lowest weighted sum of named fields. | `terms`, `margin`, `unreported` |
<!-- scorers: end -->

### Pickers

<!-- pickers: begin -->
| Name | What it picks | Parameters |
|---|---|---|
| `best` | The highest combined score, with a seeded draw among ties. | `sample` |
| `round-robin` | The next worker in rotation. | None |
| `random` | A worker drawn by the request's seed. | None |
| `power-of-two` | The better-scored of two random workers. | None. Needs a scorer. |
| `count-first` | The fewest requests in flight, then the highest score. | None |
| `power-of-two-count-first` | Of two random workers, the one with fewer requests in flight. | None. Needs a scorer. |
| `passthrough` | The first worker in the host's order. | None |
| `manual` | The worker that the binding's session rule assigns or pins. | None. Takes no scorer. |
| `best-with-temperature` | A worker drawn by score under a temperature, with the request's seed. At 0 it picks as `best`. | `temperature` |
<!-- pickers: end -->

## Run it

Start the SMG gateway with `--grand-central on` to route by Grand Central, in the gateway's own process. Add `--policy-spec FILE` to run a policy spec of your own. A gateway whose every router is a third-party provider's starts no engine: see [the options](docs/design.md#93-the-options).

### In a host process

A host program links the library and decides in its own process. The example program is a small host:

```sh
cargo run -p smg-grand-central --features in-process --example in_process
```

It does three things:

- It starts the engine once, over its worker registry (`InProcess::start`).
- It asks for a worker with one call for each attempt of a request (`InProcess::place`).
- It reports when each request went out and how it ended.

A host that keeps its own list of workers can call `Engine::decide` directly, as the test under [Try it](#try-it) does.

### As a standalone service

The service is one binary. Build it from a checkout with `protoc` installed. Save the first policy spec above as `policy.yaml` in the checkout root, then run:

```sh
cargo build --release --locked -p smg-grand-central --features controller
target/release/smg-grand-central --controller-id controller-0 --spec-file policy.yaml \
  --gateway-listen 127.0.0.1:30100 --control-listen 127.0.0.1:30101 \
  --replication-listen 127.0.0.1:30102 --admin-listen 127.0.0.1:30103 \
  --identity-as-told gateway,control
```

- Register each worker with the `RegisterWorker` call on the control listener.
- Ask for a worker with `Session` and `Decide` on the gateway listener.
- The service checks a changed policy spec before it replaces the running one.
- An SMG gateway under the service places its pair router's token count itself. [The service page](docs/service.md#a-gateway-that-calls-the-service) says why.

[The controller's wire test](tests/controller_cases/decisions.rs) shows registration and the decision stream end to end. The service page lists every [flag](docs/service.md#start-the-service) and every [call](docs/service.md#a-gateway-that-calls-the-service).

## Presets

A *preset* is a complete policy spec under a name. `PolicySpec::preset("least_load")` builds one.

| Preset | How it chooses |
|---|---|
| `random` | Draws among the workers that pass its filters. |
| `round_robin` | Rotates through the workers. |
| `passthrough` | Takes the first worker in the host's order. |
| `power_of_two` | Compares the estimated waits of two random workers. |
| `least_load` | Favors the shortest estimated wait. |
| `consistent_hashing` | Favors the routing key's owner on a hash ring. |
| `prefix_hash` | Places by the routing key, else by the prompt's prefix. |
| `manual` | Places a routing key at random once, then keeps it there. |
| `cache_aware` | Blends cache warm-up, prefix reuse and least load. |
| `bucket` | Groups prefill prompts by size. |

Each preset has one profile, the same three filters and a binding for every model. [Presets](docs/presets.md) shows each preset's spec.

## Extend it

A host can add stages of its own in three ways:

- **A Rust stage.** Implement `Filter`, `Scorer` or `Picker` and register it in the host's stage catalog. See [Register a Rust stage](docs/extending.md#register-a-rust-stage) and the [example program](../../examples/grand-central).
- **A WebAssembly component.** Compile a component for the `smg:policy` package and load it in the host. See [Load a WebAssembly component](docs/extending.md#load-a-webassembly-component) and the [WIT file](contracts/smg-policy.wit). A policy spec can name a loaded component: see [Name a plugin in a spec](docs/extending.md#name-a-plugin-in-a-spec).
- **A gRPC plugin.** Implement the `PolicyPlugin` service and let the host call it. See [Call a gRPC plugin](docs/extending.md#call-a-grpc-plugin) and the [service contract](contracts/policy_plugin.proto). A policy spec can name a loaded plugin of either kind.

## Reference

[REFERENCE.md](REFERENCE.md) holds the detail. It still calls the policy spec "the policy document".

- [The policy spec](docs/policy-spec.md): its fields, [bindings](docs/policy-spec.md#bindings) and [plans](docs/policy-spec.md#plans)
- [Prefill and decode pairs](docs/policy-spec.md#prefill-and-decode) and [encode with a pair](docs/policy-spec.md#encode-with-a-pair)
- [Overload](docs/policy-spec.md#overload), [sessions](docs/policy-spec.md#sessions), [a request's key](docs/policy-spec.md#the-requests-key), [shadows](docs/policy-spec.md#a-shadow-profile), [canaries](docs/policy-spec.md#a-canary-profile) and [reserved fields](docs/policy-spec.md#reserved-fields)
- [Signals a decision can read](docs/embedding.md#signals-a-decision-can-read)
- [Decisions and refusals](docs/guarantees.md#decisions-and-refusals) and [updating a policy spec](docs/guarantees.md#updating-a-spec)
- [Explain and metrics](docs/metrics.md)
- [Worker discovery](docs/service.md#worker-discovery) for the standalone service
- [Benchmarks and regression gates](docs/benchmarks.md)
- [The design document](docs/design.md)

## Not built yet

- An SMG gateway that asks a standalone service for an encode request that names its worker or carries no item, or for an encode request's later decode. Its HTTP routers ask for a single request, typed or streamed through, a multipart transcription, a pair and a pair's later decode.
- An SMG gateway that asks a standalone service for a gRPC retry, or for a gRPC first attempt held to one runtime and transport. Its gRPC routes ask for every other first attempt but the encode requests named above, and for a pair's later decode.
- An SMG gateway under a standalone service that presents its client certificate to a followed worker. HTTP/2 on a clear-text URL to a followed worker that discovery did not find by an `http://` address.
- An SMG gateway that presents a certificate of its own to a standalone service. Under `--grand-central-ca-cert-path` it proves the service's certificate, and the service takes the gateway's name as told.
- A match on a prompt size, a header, a tenant or a priority beside three things. A spec with one is refused if it also has a routing key, a shadow or a `consistent-hash` scorer.
- A pair plan beside such a match, outside one case. A `pd-pair` or an `epd` binding can match on a prompt size or a header where the engine runs in its host's own process. The standalone service and `override: allowed` on such a binding stay refused.
- A tenant or a priority on an `epd` binding beside such a match. Every host refuses each. A `pd-pair` binding takes each where a binding of one profile does.
- A decode profile or an encode profile chosen by the request. `pd-pair` or `epd` bindings that can take one model's requests name one decode profile, one encode profile, one `overload` block and the same labels. They differ in the rest of `match`, in the prefill profile and in `sessions`.
- In the standalone service, two profiles with `prefix-affinity` or `warmup-slice` for one model beside such a match, where both read rows of their own. An SMG gateway takes them. Two that read the same rows are taken everywhere. No side of a `pd-pair` or an `epd` binding can name one.
- An admission that is on in an SMG gateway and in the standalone service. Each refuses it until a gateway shows its counts. A host that links the library runs one, unless its catalog says `keying_by_binding`: under `log-only`, and `enforce` where it holds requests. [The admission step](docs/admission.md) is the design.
- An admission's `share` under 1 beside `log-only`, a line that reads a signal, the `epd` plan and a binding's labels. Each is refused. So is an admission beside a `rule_placed: untold` sessions rule. Under `log-only` a judged request books no part of a line ahead of its send.
- An admission's rate limits. A spec lists them under `limits`, and each is checked for its shape. No build counts one yet, so an admission that is on and states a limit is refused. [The rate limit](docs/rate-limit.md) is the design.
- `override: allowed` in an SMG gateway and in the standalone service. Neither hands the engine a profile's name yet, and each refuses a spec that writes the word. A host that links the library can run it.
- A `canary` profile for the encode side of `epd`. A canary under `epd` decides its pair, and each item's encoder runs the binding's own encode profile.
- A `canary` under `pd-pair` or `epd` in the standalone service. A host takes it where its catalog says that a later decode is handed its pair's first decision (`StageRegistry::following_first_decisions`). An SMG gateway says so. The standalone service takes that word off every catalog, and refuses a spec that writes one.
- A `canary` under `epd` by `tenants`. An encode request states no caller yet, so every host refuses a spec that writes one.
- A `canary` under `pd-pair` or `epd` in a spec that matches on a prompt size, a header, a tenant or a priority. Every host refuses it.
- A plugin loaded with no host code. A policy spec names a plugin that host code loaded.
- A prefill-decode pair with `manual` on one side and sticky sessions (`--routing-key-override`) on the other. A binding holds one sessions rule, so the gateway refuses to start. Run `manual` on both sides, run `consistent_hashing` in its place, or switch the override off.

The reference has the [whole list](REFERENCE.md#what-is-not-built-yet).
