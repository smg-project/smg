# Grand Central

Grand Central chooses the worker that serves each request: a *worker* is one model server that can answer requests.
You write its rules in a *policy spec*, a YAML or JSON file.
It runs inside the SMG gateway, in a standalone controller that several gateways ask, or inside a Rust program of your own.

## Three ways to run the gateway

| Mode | Who chooses the worker | Who keeps the worker list | How to turn it on |
|---|---|---|---|
| The gateway's [built-in policies](docs/glossary.md#first-words) | The gateway | The gateway | `--grand-central off` (kept for this release) |
| Grand Central in the gateway | Grand Central, inside the gateway | The gateway | Nothing: `--grand-central` is `on` by default. |
| Grand Central in a controller: *remote mode*, a preview | The controller, for every gateway; a gateway decides by itself [when no usable answer comes in time](docs/run-as-a-service.md#4-what-the-gateway-still-decides-by-itself). | The controller | `--grand-central-address HOST:PORT` |

The *worker list* is the set of workers to choose from: whoever keeps it registers or discovers the workers, and checks their health.

Remote mode is a preview in this release.
It works as these pages say, within the limits they list, and its behaviour and its wire may still change in a later release.
[What remote mode cannot do yet](docs/run-as-a-service.md#what-remote-mode-cannot-do-yet) and [What works where](docs/what-works-where.md) list the limits.

Under `--grand-central on`, your `--policy` flags still work: the gateway builds the spec that they mean.
`--print-policy-spec` prints that spec, so you can start from it.
Add `--policy-spec FILE` to run a spec of your own instead.

## A policy spec

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
```

A *profile* is one way to choose a worker.
A *binding* says which requests use which profile.
This spec has no bindings, so its one profile serves every request that one worker answers alone, whatever its model.
[Write a policy spec](docs/write-a-spec.md) covers the file's shape, and how to check a spec before it runs.

A [`pd-pair` binding](docs/policy-spec.md#a-pair-beside-a-match-on-the-request) chooses a prefill worker and a decode worker.
For example, long prompts can favor a worker that holds their prefix while short prompts take turns.
When a policy matches on request facts, `epd` sides and compare profiles cannot read prompt holders.

## How a decision works

A profile runs three steps over the workers that serve the request's model:

1. **Filter.** Each filter drops workers that should not take the request.
2. **Score.** Each scorer rates the workers that are left, from 0 to 1.
3. **Pick.** One picker chooses from the scores: one worker, and up to three alternates in case that worker cannot take the request.

A decision that finds no worker is a *shed*: a refusal that names its reason and, usually, the stage or check that stopped the decision.
A *stage* is one filter, scorer or picker.

By default, a request that one worker answers alone is not refused at once: its filters run again, and `not-overloaded` drops nobody.
If that still leaves no worker, the filters run once more and let in workers that only look unresponsive.
[How a decision works](docs/how-a-decision-works.md) follows one request through each step.

## Where to go next

| You want to | Read |
|---|---|
| See it work in five minutes | [Try it in five minutes](docs/try-it.md) |
| Run it inside one gateway | [Run Grand Central inside the gateway](docs/run-in-the-gateway.md) |
| Run one controller for several gateways | [Run Grand Central as a service](docs/run-as-a-service.md) |
| Write or check a spec by hand | [Write a policy spec](docs/write-a-spec.md) |
| Try a change to a spec before it decides every request | [Try a change safely](docs/try-a-change-safely.md) |
| Send requests to the least busy worker | [Route by load](docs/route-by-load.md) |
| Send requests to where their prompt is cached | [Route by cache](docs/route-by-cache.md) |
| Keep a user's requests on one worker | [Keep a user on one worker](docs/keep-a-user-on-one-worker.md) |
| Hold batch work back while the workers are busy | [Hold low-priority requests under pressure](docs/hold-low-priority-requests.md) |
| Give each tenant a budget of requests or tokens | [Rate limit tenants](docs/rate-limit-tenants.md) |
| Run separate workers that read the prompt (prefill), write the answer (decode) and prepare images or other media (encode) | [Prefill-decode and encode](docs/prefill-decode-and-encode.md) |
| Know what to watch and alert on | [Watch it](docs/watch-it.md) |
| Plan for outages | [What breaks when a part fails](docs/what-breaks-when-a-part-fails.md) |
| Find out which program runs a feature | [What works where](docs/what-works-where.md) |

## Look something up

- [The reference tables](docs/reference-tables.md): the built-in stages, the controller's flags and limits, the gateway's answers and the refusal names.
- [The spec field reference](docs/spec-field-reference.md): every field of a spec, with its type, bounds and default.
- [The policy spec](docs/policy-spec.md): every rule of each field.
- [The glossary](docs/glossary.md): the words these pages use.
- [Presets](docs/presets.md): each built-in spec that a `--policy` value names.

## In a Rust program of your own

The crate, a Rust package, is `smg-grand-central`.
A Rust program can link it, run a spec over its own workers, and add stages of its own.
The example program is a small host:

```sh
cargo run -p smg-grand-central --features in-process --example in_process
```

[Embed the engine](docs/embedding.md) covers a program that decides in its own process.
[Extend the engine](docs/extending.md) covers stages of your own: a Rust stage, a WebAssembly component or a gRPC plugin.

## Not built yet

[What works where](docs/what-works-where.md) sets each feature against the four programs that run a spec.
The reference describes cases that are not built yet or not planned, and what the build does in each: [What is not built yet](REFERENCE.md#what-is-not-built-yet).
The reference calls the policy spec "the policy document".
