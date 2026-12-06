# Grand Central

Grand Central chooses the worker that serves each request.
You write the rules in a *policy spec*, a YAML or JSON document.
The same Rust library runs inside a host process and behind a standalone gRPC service.

## Try it

Run one decision from a checkout.
It needs no running service.

```sh
cargo test -p smg-grand-central --locked --lib the_pick_orders_targets_best_first_and_names_the_survivors
```

The test asks for a worker among three, with five, one and three requests in flight.
It checks that the worker with one request comes first.

This policy spec describes the profile the test runs:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-tried]
    score: [least-requests]
    pick: best
```

A *profile* is one way to choose a worker.
A *binding* says which models use a profile.
This spec has no bindings, so its one profile serves every request that takes one worker, whatever its model.
[Write a policy spec](docs/write-a-spec.md) covers the file's shape, its bindings and how to check a spec before it runs.

## How a decision works

A profile runs three steps over the workers that serve the request's model.

1. **Filter.**
   Each filter drops workers that should not take the request.
   A *hard* filter may drop every worker.
   A *soft* filter steps aside when it would drop the last ones.

2. **Score.**
   Each scorer rates the workers that are left from 0 to 1.
   Above, `least-requests` rates the worker with the fewest requests in flight highest.

3. **Pick.**
   One picker chooses from the scores.
   A pick names the chosen worker and up to three alternates, best first.

A decision that finds no worker is a *shed*: a refusal that names its reason and a stage or constraint.
As a rule it names the one that stopped the decision; a pair's shed can name another.
By default a single profile first tries again with the overload veto lifted, then with liveness doubts lifted.
See [Decisions and refusals](docs/guarantees.md#decisions-and-refusals).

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

The combined score is the weighted average of the scorers.
A bare name has weight 1, so `least-load` counts for three quarters here.

[How a decision works](docs/how-a-decision-works.md) follows one request through each step, with a gateway's answers and a list of terms.

## Built-in stages

A *stage* is one filter, scorer or picker.
The [stages page](docs/stages.md) has each stage's rules, defaults and limits.
[Route by load](docs/route-by-load.md) shows the stages that follow a worker's load, with a worked example.
[Route by cache](docs/route-by-cache.md) shows the three presets that route by a prefix cache, with each one's settings.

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

Start the SMG gateway with `--grand-central on` to route by Grand Central, in the gateway's own process.
Add `--policy-spec FILE` to run a policy spec of your own.
[Try it in five minutes](docs/try-it.md) starts such a gateway over two mock workers and reads a decision back.
[Run Grand Central inside the gateway](docs/run-in-the-gateway.md) has the three flags, what the start refuses and what changes for your metrics.
A gateway whose every router is a third-party provider's starts no engine: see [the options](docs/design.md#93-the-options).

A request can name the profile that decides it in the header `x-smg-policy-profile`, where its binding says `override: allowed`.
[The policy spec](docs/policy-spec.md#a-request-that-names-its-profile) has the rules.

[Rate limit tenants](docs/rate-limit-tenants.md) gives each tenant a budget of requests and tokens for a minute, with a worked spec.
[Hold low-priority requests](docs/hold-low-priority-requests.md) shows how an admission holds a pool's low-priority requests while the pool is busy, with a worked spec.

### In a host process

A host program links the library and decides in its own process.
The example program is a small host:

```sh
cargo run -p smg-grand-central --features in-process --example in_process
```

It does three things:

- It starts the engine once, over its worker registry (`InProcess::start`).

- It asks for a worker with one call for each attempt of a request (`InProcess::place`).

- It reports when each request went out and how it ended.

A host that keeps its own list of workers can call `Engine::decide` directly, as the test under [Try it](#try-it) does.

### As a standalone service

The service is one binary.
Build it from a checkout with `protoc` installed.
Save the first policy spec above as `policy.yaml` in the checkout root, then run:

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

- An SMG gateway under the service places its pair router's token count itself.
  [The service page](docs/service.md#a-gateway-that-calls-the-service) says why.

[Run Grand Central as a service](docs/run-as-a-service.md) has the operator's steps, what a gateway under the service still decides by itself, and what the service cannot do yet.

[The controller's wire test](tests/controller_cases/decisions.rs) shows registration and the decision stream end to end.
The service page lists every [flag](docs/service.md#start-the-service) and every [call](docs/service.md#a-gateway-that-calls-the-service).
[What breaks when a part fails](docs/what-breaks-when-a-part-fails.md) says what happens to requests when a controller, a gateway or a worker fails, and what to do.

## Presets

A *preset* is a complete policy spec under a name.
`PolicySpec::preset("least_load")` builds one.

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

Each preset has one profile, the same three filters and a binding for every model.
[Presets](docs/presets.md) shows each preset's spec.
[Keep a user on one worker](docs/keep-a-user-on-one-worker.md) explains a request's key, a sessions rule and the `manual` preset for an operator.

## Extend it

A host can add stages of its own in three ways:

- **A Rust stage.**
  Implement `Filter`, `Scorer` or `Picker` and register it in the host's stage catalog.
  See [Register a Rust stage](docs/extending.md#register-a-rust-stage) and the [example program](../../examples/grand-central).

- **A WebAssembly component.**
  Compile a component for the `smg:policy` package and load it in the host.
  See [Load a WebAssembly component](docs/extending.md#load-a-webassembly-component) and the [WIT file](contracts/smg-policy.wit).
  A policy spec can name a loaded component: see [Name a plugin in a spec](docs/extending.md#name-a-plugin-in-a-spec).

- **A gRPC plugin.**
  Implement the `PolicyPlugin` service and let the host call it.
  See [Call a gRPC plugin](docs/extending.md#call-a-grpc-plugin) and the [service contract](contracts/policy_plugin.proto).
  A policy spec can name a loaded plugin of either kind.

## Reference

[REFERENCE.md](REFERENCE.md) holds the detail.
It still calls the policy spec "the policy document".
[The glossary](docs/glossary.md) lists the words these pages use, each with its meaning.
[The reference tables](docs/reference-tables.md) list the built-in stages, the controller's flags and limits, the gateway's answers and the refusal names.

- [The policy spec](docs/policy-spec.md): its fields, [bindings](docs/policy-spec.md#bindings) and [plans](docs/policy-spec.md#plans)
- [The spec field reference](docs/spec-field-reference.md): every field of a spec in tables, with its type, bounds and default
- [Prefill and decode pairs](docs/policy-spec.md#prefill-and-decode) and [encode with a pair](docs/policy-spec.md#encode-with-a-pair)
- [Prefill-decode and encode](docs/prefill-decode-and-encode.md): the three plans, how a pair is picked and how strictly it must match, with a worked example
- [Overload](docs/policy-spec.md#overload), [sessions](docs/policy-spec.md#sessions), [a request's key](docs/policy-spec.md#the-requests-key), [shadows](docs/policy-spec.md#a-shadow-profile), [canaries](docs/policy-spec.md#a-canary-profile) and [reserved fields](docs/policy-spec.md#reserved-fields)
- [Signals a decision can read](docs/embedding.md#signals-a-decision-can-read)
- [Decisions and refusals](docs/guarantees.md#decisions-and-refusals) and [updating a policy spec](docs/guarantees.md#updating-a-spec)
- [Explain and metrics](docs/metrics.md)
- [Watch it](docs/watch-it.md): the series to watch, what to alert on and how to read one decision
- [Worker discovery](docs/service.md#worker-discovery) for the standalone service
- [Benchmarks and regression gates](docs/benchmarks.md)
- [The design document](docs/design.md)

## Not built yet

[What works where](docs/what-works-where.md) sets each feature against the four programs that run a policy spec.

- An SMG gateway that asks a standalone service for an encode request with an item that names its worker.

- An SMG gateway under a standalone service that presents its client certificate to a followed worker.

- HTTP/2 on a clear-text URL to a followed worker that discovery did not find by an `http://` address.

- An SMG gateway that presents a certificate of its own to a standalone service.

- A match on a request's estimated uncached tokens (`match.uncached_tokens`) under a standalone service, or on a `pd-pair` or an `epd` binding.

- A match on that estimate beside `override: allowed`.

- A match on a prompt size, estimated uncached tokens, a header, a tenant or a priority beside a target source in a routing key.

- Such a match beside a second `consistent-hash` profile of another rule for one model's requests, in a host that lends its ring and makes its own requests.

- Such a match beside two sides of one `pd-pair` or `epd` binding with `consistent-hash` of two rules.

- Such a match beside a second `consistent-hash` profile that no binding names, in a spec where no binding says `override: allowed`.

- Such a match beside a shadow profile with `prefix-affinity` or `warmup-slice`.

- A `pd-pair` binding beside a match on a prompt size or a priority, on an SMG gateway's HTTP pair router under a standalone service: no case checks those yet.

- An `overload` block chosen by the request: not planned.
  A host builds its workers with one default set of thresholds, and an SMG gateway's routes read one shed word for the process.

- In the standalone service, two profiles with `prefix-affinity` or `warmup-slice` for one model beside such a match, where both read rows of their own.

- A routing key on a `pd-pair` or an `epd` binding beside such a match.

- A `pd-pair` or an `epd` side's shadow with `consistent-hash` beside such a match.

- A `consistent-hash` profile on a side of a `pd-pair` binding that names a canary, beside such a match.

- Under the `epd` plan, an admission that holds requests through the standalone service, and a `sent.` term on a line of the encoders' pool.

- An admission's line that reads `sent.uncached_tokens` under a standalone service, or on a side of a `pd-pair` or an `epd` binding.

- Under a controller, a limit that counts a response's tokens: [the rate limit](docs/rate-limit.md) is the design.

- A `canary` under `epd` in a spec that matches on a prompt size, estimated uncached tokens, a header, a tenant or a priority.

- A plugin loaded with no host code.

- A prefill-decode pair with `manual` on one side and sticky sessions (`--routing-key-override`) on the other.

The reference says each case whole, with what refuses it and where it runs: the [whole list](REFERENCE.md#what-is-not-built-yet).
