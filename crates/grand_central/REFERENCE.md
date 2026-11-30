# Grand Central

Grand Central chooses which workers serve a request. One versioned YAML or JSON document composes health and capacity filters, weighted scores for load or cache locality, and a picker with alternates. Bind profiles by model and phase, keep related requests on a worker, or choose compatible workers for split requests. The same Rust library runs in a host process and behind the standalone gRPC service. The service validates a new document before it replaces the running one and can explain sampled picks and sheds.

## First decision

From a checkout, run the small in-process example with three ready workers. It checks that the worker with one request in flight comes first, followed by the workers with three and five. It needs no running service.

```sh
cargo test -p smg-grand-central --locked --lib the_pick_orders_targets_best_first_and_names_the_survivors
```

This document describes that profile. With one profile, an omitted or empty `bindings` list uses it for every model and phase under the `single` plan.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-tried]
    score: [least-requests]
    pick: best
```

1. **Filter.** Start with the model's pool for the requested role. Hard filters run first, in their written order. An empty hard pass usually sheds. A soft filter that would empty the pool leaves it as it was before that filter. Overload and liveness have [fallback rules](docs/guarantees.md#decisions-and-refusals).
2. **Score.** Each scorer rates the rows it is asked to compare from 0 to 1, higher first. The combined score is a weighted average. A bare name has weight 1. A mapping puts the weight beside that scorer's other parameters. In the next document the weights give `least-load` three quarters of the combined score.
3. **Pick.** Every profile has one picker. A pick carries up to four ordered targets. A shed gives a reason and a stage or constraint: the one that stopped the decision, but for two sheds of a pair. The picker can narrow the comparison before scoring.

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

## Built-in stages

The stock filters, scorers and pickers stand on [a page of their own](docs/stages.md), each with its rules, its parameters and their defaults.

## Signals a decision can read

What feeds each signal, and the views a host supplies, stand on [the embedding page](docs/embedding.md#signals-a-decision-can-read).

## Run it

The standalone service stands on [a page of its own](docs/service.md): its flags, its worker discovery, the calls it serves and the client a host calls it with. A host that decides in its own process reads [Embed the engine](docs/embedding.md).

## Extend it

A Rust stage, a WebAssembly component and a gRPC plugin stand on [a page of their own](docs/extending.md).

### Register a Rust stage

[Register a Rust stage](docs/extending.md#register-a-rust-stage) on that page shows how a host registers one. [A stage with parameters](docs/extending.md#a-stage-with-parameters) shows a scorer with typed parameters.

## Policy document reference

The document's fields, its bindings and its plans stand on a page of their own: [The policy spec](docs/policy-spec.md).

## Guarantees and limits

What a decision books, what the service refuses and how a spec is updated stand on [a page of their own](docs/guarantees.md).

## Explain and metrics

Sampled decisions, the service's series, the plugins' stats and the gateway's routing metrics stand on [a page of their own](docs/metrics.md).

## Presets

Each preset's spec, and the presets a host builds in code, stand on [a page of their own](docs/presets.md).

## Cost and regression gates

The benchmarks, the gates and how a gate judges stand on [a page of their own](docs/benchmarks.md).

## A worker's row

A worker's row, its bounds and the door that writes it stand on [a page of their own](docs/worker-rows.md). So do the reads of a host that keeps worker objects, and the worker jobs of a host with a local store.

## What is not built yet

- A decode asked again by a guard its host asked over a link (`DecisionGuard::asked`). Such a guard states its later decode and sends the decode its answer named. It asks no other: `decide_decode` refuses a handle over a link, and the decode call's two halves are the placing call's.
- A choice by the media a worker can process, outside `epd`. No built-in filter reads it.
- A binding that matches on labels (`match.labels`). The field is in the schema. A document that sets it is refused. An empty list sets nothing.
- A binding that matches on a fact of the request, beside seven things. The fields are `match.prompt_tokens`, `match.tenant`, `match.priority` and `match.header`. A document that states one is refused where a binding of it states a plan of several sides, a sessions rule, a routing key, a shadow or `override: allowed`. It is refused too where a profile of it reads a hash ring (`consistent-hash`). Such a document holds one profile that reads who holds a prompt (`prefix-affinity`, `warmup-slice`), and a second one is refused. Each refusal names the path of what stands beside the field.
- A binding that matches on a tenant or a priority band (`match.tenant`, `match.priority`) in an SMG gateway or the stock controller. The engine takes each field from a host whose stage catalog says it states that fact: `StageRegistry::stating_tenants` and `StageRegistry::stating_priorities`. Neither shipped host says so yet, and each refuses the field by its path.
- A pair's shadows at an encode request's first decision, beside a side its sessions rule or its picker's assignment places and through a served controller, and plugin stages in a shadow profile. An encode request that names a worker and is answered as a pair is shadowed as a pair.
- `admission` on a binding, and `issue_session_id` in a sessions rule.
- A request that names its profile (`override: allowed`) through an SMG gateway or the stock controller. Neither hands the engine a name yet, and each refuses a document that writes the word. A host that links the library hands one with `InProcess::place_overriding`.
- `override: allowed` under `pd-pair` and `epd`. One name says no side of a pair, and a document that writes the word there is refused.
- A `canary` under `pd-pair` or `epd`, or through the stock controller. A `canary` by `tenants` under a host that states no request's tenant: an SMG gateway states none yet. A `canary` on a `single` binding is decided in a host's own process, by `percent`, by `tenants` or by `header`. It stands beside a `shadow` on that binding, and in a document that matches on a fact of the request.
- A canary profile that would read cached-block rows or a hash ring place of its own, or that holds a plugin stage.
- Two settings of `prefix-affinity`: `accounting_ttl_ms` and `spill.uncached_credit`.
- The record of sent prefixes on a standby. A standby starts with an empty record.
- A word for a controller's answer the host gave up: one none of whose targets held, or one held past its dispatch deadline. The host's own engine decides such a request. `Asked::unavailable` reads `None` for it, as for a request the call does not ask, and both placements name a profile of the host's own.
- The end of a decode a host's own engine takes again, told to its controller. The decode call's second half (`Placement::decode_placed`) does not read the new decode's row yet. Such a pair tells its prefill's end alone.
- The wire's `prompt_text`. A controller does not hash a foreign host's text yet. It answers such a request `Busy`, as before.
- Cache events from an engine that asks for a key. A worker object's engine connection carries no key, so an engine that asks for a key gives the stock controller no stream. Every replica of the stock controller opens a cache-event stream to each gRPC worker whose row asks for events and names a model. A row that a `RegisterWorker` call registered keeps its stream while the active document reads no index. A row the controller's discovery made states its word again behind each document applied later, and once more one check interval behind that. A host built with the `worker-host` feature has the feed's two parts: `worker_host::KvAdapter` writes a worker's cache events to the index, and `worker_host::KvHost` gives each event subscription its row. A host that opens a row's feed without the row's cache group state clears the row's blocks and cursor first, so the subscription starts at the head of the stream. Where the row's earlier stream is still being removed from it, the opening waits for that removal's end: the new subscription then reads no cursor the removal takes away, and the removal passes over none of its batches.
- One more input in the stock controller. A worker's circuit-breaker bit is read from two places there: the worker's own object, and a veto of the asking gateway that holds, as its breaker's open window does. Such a veto takes the worker out of that gateway's decisions, and no rule lifts it. Its row reads as stalled too, as under every veto of that gateway, so a filter that reads the stalled bit refuses it. The object's breaker hears a request's end from a gateway's `Completed` frame, for a lease on file and for a request the gateway decided itself: the service page has [the rule](docs/service.md#what-each-call-does). The SMG gateway sends no completion of a request it decided itself yet, and a standby's breakers start closed when it takes the lead.
- An engine connection over the host-local ZMQ wire. A controller built with the `worker-host` feature hands each worker object a gRPC connector alone, and an object connects to its engine at its first use. A worker that serves only the ZMQ wire gets no connection there, so nothing that controller reads from an engine reaches it for that worker. The controller sends such a worker no health probe: a row that names its one gateway is host-local, and the controller cannot dial it. Its row turns ready by its registration's connect signal, which a row whose policy turns probes off gets; with its probes on, nothing readies it yet. No field of a registration or of a worker object names a gateway yet, so the controller's doors refuse a worker of that wire.
- A probe with a key, but for an HTTP worker the controller's discovery found: its probe carries the worker key of the controller's start. The probe of any other worker carries no API key. An HTTP worker's URL userinfo goes out as Basic authentication, as the HTTP client sends it for every call. A gRPC worker's channel cuts the userinfo, so its probe carries no credential.
- A count of the controller's probes in its own metrics. The worker crate counts each probe in a recorder the controller does not install.
- A probe schedule kept across a change of leader. A new leader probes at once each worker that has no verdict on that replica, and each other worker after its own interval.
- A driver for the leader's own doubt of a worker. The store takes no such write, and a standalone controller's decision reads a worker's stalled bit on the worker's own object and in the asking gateway's vetoes. The object's bit is written by the worker crate's liveness check, which runs with its load monitor: a replica runs that monitor while it leads. A host says a veto of either kind over its link with `Link::veto`. No SMG gateway says one yet.
- A plugin that a stock program loads. The document's `plugins` block names a plugin that a host loaded in code, a WebAssembly component or a gRPC service. Neither the gateway nor the stock controller takes a list of plugins yet.
- Two of the nine slices of the snapshot call, `GetSnapshot`. The stock controller serves the worker rows, their health, their load reports, the leases in flight, the spec's status, the cache index's summary and the gateways. It refuses a request for any other slice by the slice's name, and a request that names no slice asks for all nine. It also refuses a request for identifiers in clear. A health row's `probe_failures` and `since_ms` read zero, and so does a gateway row's `leases`: the stock controller tells none of the three.
- The audit mode of the apply call.
- A promise that the successor `StepDown` names takes the lease. The call serves a name as a preference: the named standby steps for the lease first. A standby that read no name can take ahead of it, and so can one whose own step fell first. The call's answer does not say who took: `Leader` does.
- Flags for the timing of a discovery registration.
- TLS on a gRPC worker's channel. The channel is clear text, so the client identity and the private CAs of a controller's start reach its HTTP workers alone.
- A second sessions rule on a binding. A prefill-decode pair with `manual` on one side beside a side the sticky override places would need one. The routing settings refuse that pair, and the refusal names three ways out: `manual` on both sides, `consistent_hashing` in the manual side's place, or the override off.
- A gateway that asks a standalone controller for its decisions.
- Four things of a pushed document, on an SMG gateway under a controller. The gateway runs the document its controller pushes, but pairs and sheds by its start's words: `plans.pd-pair.pairing` and the overload block's `shed` come from the document the gateway was started with, else from `--pd-pairing-mode` and `--worker-overload-shed`. The trees the gateway lends its engine keep the block size they were made with, whatever `view.block_size` a push states. And a shadow profile on a single request's binding outside the `single` phase, which a start refuses, is loaded and never runs.
