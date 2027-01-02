# What works where

This page is for an operator who gets a refusal that says "not in this build", and wants to know where the feature does run.
It sets each feature of a [policy spec](policy-spec.md) against the four programs that run one.
[The glossary](glossary.md) explains the terms this page uses.

## The four programs

A *controller* is Grand Central's standalone service: the `smg-grand-central` program, which gateways ask for decisions.

| Program | What it is |
|---|---|
| Gateway alone | An SMG gateway with `--grand-central on` and no controller. |
| Gateway under a controller | An SMG gateway that asks a controller, with `--grand-central-address`. A preview in this release. |
| Controller | The standalone `smg-grand-central` program. A preview in this release. |
| Library | A Rust program that links the crate, built with its `in-process` Cargo feature. |

A gateway under a controller runs in *remote mode*, and the controller is the program that it asks.
Remote mode is a preview in this release.
It works as these pages say, within the limits they list, and its behaviour and its wire may still change in a later release.
This page's two controller columns and [What remote mode cannot do yet](run-as-a-service.md#what-remote-mode-cannot-do-yet) list the limits.

The *validator* checks a spec before a program runs it.
A library program gives the validator a *stage catalog*: the list of stages the program offers.
The catalog also declares what the program supports, by one call for each ability.
The Library column gives the call that a feature needs: without it, the validator refuses the field as not in this build.
[What a host says on its catalog](extending.md#what-a-host-says-on-its-catalog) describes each call.

## What a cell says

**Yes** means that the program runs the feature.
In the two gateway columns, it also means that one of the gateway's own tests runs the feature there.
**Not yet proved** means that the program accepts the feature, and that none of the gateway's tests runs it there yet.
**No** means that the program refuses the feature, or that the feature is not built there.
Any other cell says in a few words what the program does in that case.

## Spec features

A binding has one of three [plans](policy-spec.md#plans): `single`, `pd-pair` for a prefill-decode pair, or `epd` for an encode request.
A *match on the request* is a binding's match on a prompt size, a header, a tenant or a priority.
A match on an estimate of the prompt's uncached tokens has a row of its own: no row that names a match on the request speaks of it.

| Feature | Gateway alone | Gateway under a controller | Controller | Library |
|---|---|---|---|---|
| [Profiles](policy-spec.md#profiles), [bindings](policy-spec.md#bindings), [presets](presets.md), [`view`](policy-spec.md#the-view), [`index`](policy-spec.md#index) | Yes | Yes | Yes | Yes |
| [`match.tenant`](policy-spec.md#the-tenant-and-the-priority-band) | Yes | Yes | Yes | `stating_tenants` |
| `match.priority` | Yes | Yes on a `single` and on a `pd-pair` binding, over gRPC and over HTTP | Yes | Yes |
| A request's [priority](policy-spec.md#tenants) | The engine reads the header and tenant under the spec | Sends the requested number before the cap | Cuts the number its gateway sends to the tenant's cap | Can supply a nonzero `PlaceRequest::priority` if the header states none |
| A named tenant's highest band, [`tenants`](policy-spec.md#tenants) | Yes on a `single` and on a `pd-pair` binding. On an `epd` binding: not yet proved | Yes over HTTP and over gRPC, on a `single` binding. On a `pd-pair` or `epd` binding: not yet proved | Yes | `stating_tenants` where a named entry writes `priority` or `max_priority`. Any catalog elsewhere |
| [`match.uncached_tokens`](policy-spec.md#the-estimated-uncached-tokens) | Yes on a `single` binding and on a `pd-pair` binding over HTTP, each beside `override: allowed` too. Yes on a `pd-pair` or `epd` binding over gRPC, not yet proved beside `override: allowed`. | Yes over gRPC on a `single` binding, beside `override: allowed` too; over HTTP and on `pd-pair`/`epd` bindings not yet proved. | Yes, on `single`, `pd-pair` and `epd` bindings, beside `override: allowed` too, by the controller's own index of cache events. | `asking_by_placing_calls` |
| [`labels`](policy-spec.md#the-workers-labels) | Yes | Yes | Yes | `holding_labels` |
| [`override: allowed`](policy-spec.md#a-request-that-names-its-profile) | Yes | Yes | Yes | `naming_profiles` |
| [`issue_session_id`](policy-spec.md#a-session-id-the-engine-issues) | Yes | Yes | Yes: it uses the id that a gateway issued | `issuing_session_ids` |
| [`peer_reads`](route-by-cache.md#read-a-prefix-from-another-worker) | Yes | Yes, under a profile that reads token block hashes | Yes, under a profile that reads token block hashes | `naming_peers` |
| [`view.routing_key`](policy-spec.md#the-requests-key), including its target entry, beside a match on the request under any plan | Yes | Yes | Yes | Yes |
| A `pd-pair` binding on the HTTP pair route, in a spec with a match on the request | Yes | Yes by a tenant, a header, a prompt size or a priority | Yes | Yes |
| A [compare profile](policy-spec.md#a-compare-profile) | Yes | Yes over gRPC: `single`, `pd-pair` and `epd` bindings. Yes over HTTP: `single` and `pd-pair` bindings. Each side at a pair's first decision. A later decode's compare profile: not yet proved | Yes | Yes |
| A [shadow](policy-spec.md#a-shadow) | Yes over HTTP, on a `single` binding | No | Yes, on a `single` binding with `labels` | `sending_copies`, on a `single` binding |
| A [canary](policy-spec.md#a-canary-profile) on a `single` binding | Yes | Yes by `tenants` and by a header, over gRPC, and by `percent` over HTTP | Yes | Yes |
| A canary by `tenants` | Yes | Yes over gRPC, on a `single`, a `pd-pair` and an `epd` binding. Over HTTP: yes on a `single` and a `pd-pair` binding | Yes | `stating_tenants` |
| A canary on a `pd-pair` or `epd` binding | Yes | Yes by `percent`, by `tenants` and by a header, over gRPC, at the pair's first decision. A later decode: not yet proved. Its own encode profile: the next row | Yes | `following_first_decisions` |
| A canary on an `epd` binding, in a spec with a match on the request | Yes by a header over gRPC, beside a match on `prompt_tokens`, with the canary's own encode profile. By `percent` and by `tenants`: not yet proved | Yes by a header over gRPC, beside a match on `prompt_tokens`, with the canary's own encode profile. By `percent` and by `tenants`: not yet proved | Yes | `following_first_decisions` |
| A canary profile whose hash ring differs from its binding's profile: in its form, in `prefix_tokens`, or in having one at all | Yes, on a `single` binding | Yes, on a `single` binding | Yes, on a `single` binding | Yes, on a `single` binding, unless the program hands the engine its own ring and builds its requests itself |
| A canary profile that reads cached-block rows where its binding's profile reads none | Yes, on a `single` binding that names no compare profile, in a spec with no match on the request | Not yet proved | Yes, on the same binding | Yes, on the same binding |
| An [admission](policy-spec.md#admissions) with unscheduled `load_limits` | Yes | Yes | Yes | Yes |
| An admission's `scheduler`: queues where requests wait while workers are busy | Yes, without `--priority-scheduler-enabled` | Yes, without `--priority-scheduler-enabled` | Yes, for a gateway that holds requests | `holding_requests` |
| More than one queue in an admission's hold, [`queues`](policy-spec.md#admissions) | Yes, without `--priority-scheduler-enabled` | Yes, without `--priority-scheduler-enabled` | Yes, for a gateway that holds requests | `holding_requests` |
| A queue's own ceiling in an admission's hold, [`limit_percent`](policy-spec.md#admissions) | Yes, without `--priority-scheduler-enabled` | Yes, without `--priority-scheduler-enabled` | Yes, for a gateway that holds requests | `holding_requests` |
| A queue's request that would wait and puts one placed request of a lower queue out, [`can_preempt`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding, ahead of an answer's first data frame. On an `epd` binding: not yet proved. [Some requests are never put out](hold-low-priority-requests.md#which-requests-it-holds) | Yes over gRPC on a `single` and a `pd-pair` binding, ahead of an answer's first data frame. Over HTTP and on an `epd` binding: not yet proved | Yes, for a gateway that holds requests and takes the wait: the controller names the request's lease to it | `holding_requests`, for each request that the program places through `InProcess::preemptible` |
| How far a put-out reaches into a queue's own requests, [`preemptible`](policy-spec.md#admissions) | `never` and `before_first_byte`: yes. On a `single` binding, over gRPC (without a client `rid`), an evicted victim is put back; other paths answer 503. `always` reads as `before_first_byte` | `before_first_byte`: yes over gRPC on `single` and `pd-pair` bindings. `never`: yes over HTTP on a `single` binding. Every other case: not yet proved. No request is put back | `never` holds, and `always` reads as `before_first_byte`. No request is put back | Yes: a request put out ahead of its first byte is put back, and under `always` one put out behind it ends |
| A queue's held request that goes ahead of higher bands once it has waited long enough, [`starvation_threshold_ms`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. On an `epd` binding: not yet proved | Yes over gRPC on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. Over HTTP, and on an `epd` binding: not yet proved | Yes, for a gateway that holds requests | `holding_requests` |
| A held request that goes ahead of its queue's first one, where it fits one worker's remaining capacity and the first one does not, [`order: first-fit`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. On an `epd` binding: not yet proved | Yes without `--priority-scheduler-enabled`: on `pd-pair` over gRPC and HTTP, and on `single` over gRPC. On `single` over HTTP and on `epd`: not yet proved | Yes, for a gateway that holds requests | `holding_requests` |
| A held request that goes ahead of earlier ones in its queue, where it leaves one worker the least remaining capacity, [`order: best-fit`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. On an `epd` binding: not yet proved | Yes without `--priority-scheduler-enabled`: on `pd-pair` over gRPC and HTTP, and on `single` over gRPC. On `single` over HTTP and on `epd`: not yet proved | Yes, for a gateway that holds requests | `holding_requests` |
| A queue's smallest held request that fits goes next, [`order: smallest-first`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding over HTTP, without `--priority-scheduler-enabled`. Over gRPC, and on an `epd` binding: not yet proved | Yes over HTTP on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. Over gRPC, and on an `epd` binding: not yet proved | Yes, for a gateway that holds requests | `holding_requests` |
| A queue's held requests that take turns by tenant, [`order: tenant-fair`](policy-spec.md#admissions) | Yes on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. On an `epd` binding: not yet proved | Yes over gRPC on a `single` and a `pd-pair` binding, without `--priority-scheduler-enabled`. Over HTTP, and on an `epd` binding: not yet proved | Yes, for a gateway that holds requests | `holding_requests` and `stating_tenants` |
| An admission's hold on an `epd` binding | Yes, without `--priority-scheduler-enabled` | Yes, without `--priority-scheduler-enabled` | Yes, for a gateway that holds requests | `holding_requests` |
| An admission's load limit of the `single` role that reads [`sent.uncached_tokens`](admission.md#a-requests-size): the tokens a worker still has to compute | Yes. A request counts whole under a profile that names no holders, and less what its worker holds under one that names them | Yes over gRPC, under a scheduler. Over HTTP: not yet proved | Yes, by the controller's own index of cache events. A request counts whole under a profile that names no holders, or where its blocks are cut at another size | Yes |
| That load limit in the `prefill` or `decode` role of a `pd-pair` or an `epd` binding | Yes on `pd-pair`: over HTTP in `prefill` and `decode`, and over gRPC in `prefill`. Over gRPC in `decode`, and on `epd`: not yet proved | Not yet proved | Yes, by the controller's own index of cache events | Yes |
| An admission's load limit of the `single` role that reads [`candidate.in_flight`](admission.md#a-requests-size): requests in flight on the worker | Yes | No | No | `counting_worker_load` |
| That load limit in the `prefill` role of a `pd-pair` or an `epd` binding | Yes on a `pd-pair` binding, over gRPC and HTTP. On an `epd` binding: not yet proved | No | No | `counting_worker_load` |
| A rate limit, `count-only` or `enforce` | Yes | Yes under `enforce`. Under `count-only`: yes on a `single` binding, over gRPC and HTTP, by admission and by tenant. On a `pd-pair` or `epd` binding: not yet proved | Yes | Yes. With a limit `by: tenant`: `stating_tenants` |
| A rate limit's [budget for one kind of token](rate-limit-tenants.md#a-budget-for-one-kind-of-token) | Yes over gRPC and HTTP by admission in `enforce`; uncached input over gRPC also by tenant and `count-only`. Otherwise not yet proved. Without cache reads, whole prompts count uncached | Yes on a `single` binding: by tenant under `enforce` over gRPC and HTTP; uncached input over gRPC also by admission and under `count-only`. `pd-pair` and `epd` bindings: not yet proved | Yes | Yes |
| A rate limit's `burst_s` | Yes by admission in `enforce`, on a `single` binding over gRPC and HTTP. Otherwise not yet proved | Not yet proved | Yes | Yes |
| A rate limit's, scheduler's or `has-capacity` [`refusal`](policy-spec.md#admissions) block: custom status and headers | Yes | Yes ([`controller/refusal-blocks`](../../gateway_e2e/cells/controller/refusal-blocks)) | Yes | `answering_refusal_blocks` |
| An admission's [`share: auto`](policy-spec.md#admissions), the default | Its part follows the count of gateways that its mesh or its Ready pods under `--router-selector` give. Any other gateway takes the whole ([`rates/two-gateways-share-auto`](../../gateway_e2e/cells/rates/two-gateways-share-auto); numbered share [`rates/two-gateways-share-half`](../../gateway_e2e/cells/rates/two-gateways-share-half)) | Yes: a pushed spec parts budgets by the controller's count ([`controller/two-gateways-alone-share-auto`](../../gateway_e2e/cells/controller/two-gateways-alone-share-auto)). A fresh gateway under a new leader reads not ready until that count, 12 seconds while its session holds | It judges at the whole share | `stating_hosts`, and a count stated through `InProcess::set_hosts`: the part follows the count. Without them the program takes the whole |
| A named tenant's own amounts under a rate limit, [`tenants`](rate-limit-tenants.md#one-tenants-own-amounts) | Yes in `enforce` on a `single` binding over HTTP, for requests and for tokens of every kind together. Otherwise not yet proved | Yes in `enforce` on a `single` binding over HTTP, for requests ([`controller/named-tenant-own-amount`](../../gateway_e2e/cells/controller/named-tenant-own-amount)). Otherwise not yet proved | Yes | `stating_tenants` |
| A [plugin](extending.md#name-a-plugin-in-a-spec) | No | No | No | Yes, loaded by the program's code |
| An [audit](guarantees.md#an-audit) of a whole spec | No | No | No (`UNIMPLEMENTED`) | No |
| A spec change without a restart | Yes: the gateway watches its spec file | Yes: the controller pushes its spec | Yes | Yes, by `InProcess::apply` |

A gateway, alone or under a controller, refuses `issue_session_id` as not in this build where the id would return under `x-request-id`.
The gateway writes its own id of the request under that header.

A gateway's start refuses some more specs for what its own settings are: [What the start refuses](run-in-the-gateway.md#what-the-start-refuses) lists them.

## Requests and workers

| Request or worker | Gateway alone | Gateway under a controller | Controller | Library |
|---|---|---|---|---|
| An [encode request](policy-spec.md#encode-with-a-pair) with an item, where the request names its worker by a number | Yes | Yes: a controller's `target-worker` shed is the answer, without classic's re-count | Yes | Yes |
| A pair's decode picked after its prefill, `decode: after-prefill` | Yes, over HTTP and over gRPC | Yes, over HTTP and over gRPC | Yes | Yes, by `constraints.decode_later` |
| A gRPC worker over TLS | No: the channel is clear text | No: the channel is clear text | No: the channel is clear text | The program connects to its own workers |
| A gRPC worker requiring an API key | Yes, with a worker key and an explicit `grpc://` address | No | Discovery can probe it but cannot share its key with gateways | The program connects to its own workers |
| A worker reached over ZMQ | Yes | No: startup refuses `--grand-central-address` beside ZMQ settings | No | The program connects to its own workers |

## Not built in any program

- Under the `epd` plan, a load limit of the encode pool that reads the tally of sends: a `sent.` name.
- A plugin without code of your own: neither the gateway nor the controller loads one from a list.
- A prefill-decode gateway with the `manual` policy on one side, where `--routing-key-override` places the other side.
- An `overload` block chosen by the request.
  This one is not planned.

## Not built under a controller

The two controller columns of the tables above say where a spec feature or a kind of worker does not run under a controller.
This list adds the limits that no table row holds.

- A gateway that presents a client certificate or an API key to a worker.
- HTTP/2 over clear text to a worker registered by a control call, even under `--upstream-http2`.
  Under that flag, a clear-text HTTP worker found by the controller's [discovery](service.md#worker-discovery) is dialed over HTTP/2 where it answered HTTP/2, with an `http://` scheme or none.
- A worker's count of failed health probes, kept when another controller replica becomes the leader.
- An exact rate limit across a leader change.
  A standby keeps [sampled spending](guarantees.md#replication) and can miss charges since the last sample.
- The record of sent prefixes, kept when another controller replica becomes the leader.
  A standby that takes the lead starts with an empty record.
- Spec writes, audits and rollbacks over gRPC (`ApplyPolicySpec` in `ENFORCE` or `AUDIT` mode, `RollbackPolicySpec`) and `--spec-store`.
  The controller requires `--spec-file` and serves reads and dry runs only.
- An exclusive claim on the lease for the successor a `StepDown` call names.
  Other standbys that read the name check again after one renew period.
  They still wait two renew periods from their first sight of the release if unsynced.
- A gateway's liveness veto of a worker, sent to the controller.
  Under a controller the gateway runs no liveness check, and sends its circuit breaker's veto alone.
- A request to the controller that carries its prompt as raw text.
  The controller answers it `Busy`, and an SMG gateway sends hashes of the prompt in its place.

[The reference](../REFERENCE.md#what-is-not-built-yet) describes the cases that are not built yet or not planned, and what the build does in each.
Each refusal that says "not in this build" has an item there.
