# Run Grand Central as a service

This page is for an operator with several gateways who wants one place to decide for all of them.
In *remote mode*, each gateway asks a standalone program, the *controller*, which worker gets each request.
The controller is the `smg-grand-central` binary.
It keeps the worker list, the policy spec and one set of request counts for all the gateways.
For one gateway by itself, run Grand Central in the gateway's own process: see [Run Grand Central inside the gateway](run-in-the-gateway.md).

Remote mode is a preview in this release.
It works as these pages say, within the limits they list, and its behaviour and its wire may still change in a later release.
[What remote mode cannot do yet](#what-remote-mode-cannot-do-yet) and [What works where](what-works-where.md) list the limits.

[Run the service](service.md) is the reference behind this page: it lists every flag and every call.
[The glossary](glossary.md#as-a-service) explains the terms.

## What remote mode looks like

Take two gateways and one controller.
A request reaches the first gateway:

| Step | Who | What happens |
|---|---|---|
| 1 | Gateway | Asks the controller for a worker and waits up to 5 ms by default. |
| 2 | Controller | Runs the policy spec over its worker list, and answers with a worker. |
| 3 | Gateway | Sends the request to that worker itself. |
| 4 | Gateway | Tells the controller when the request went out and how it ended. |

Both gateways follow one worker list, and the controller counts the requests it decides for both.

With no answer in time, the gateway decides by itself, over the worker list it got from the controller.
A copy of Grand Central runs inside each gateway for that: this page calls it the gateway's own *engine*.
So when the controller is slow or unreachable, a gateway that has a worker list still serves its requests.

One kind of request is an exception: a low-priority request that the spec *holds* in a queue while the workers are busy.
[Holds under the controller](#holds-under-the-controller) says how such a request waits.

## 1. Build and start the controller

Build it from a checkout, with `protoc` installed, the Protocol Buffers compiler:

```sh
cargo build --release --locked -p smg-grand-central --features controller,discovery
```

Without the `controller` feature, cargo builds no binary.
The `discovery` feature lets the controller find workers by itself, and turns `controller` on.

Save a policy spec as `policy.yaml`: [Write a policy spec](write-a-spec.md) shows how.
Then start the controller with that file and its four listeners:

```sh
target/release/smg-grand-central --controller-id controller-0 --spec-file policy.yaml \
  --gateway-listen 127.0.0.1:30100 --control-listen 127.0.0.1:30101 \
  --replication-listen 127.0.0.1:30102 --admin-listen 127.0.0.1:30103 \
  --identity-as-told gateway,control
```

| Listener | Default | Who uses it |
|---|---|---|
| `--gateway-listen` | `0.0.0.0:30100` | Gateways: their connections, their requests for a worker, the worker list, and `FlushWorkerCache`. |
| `--control-listen` | `0.0.0.0:30101` | Operators: worker registration and the spec's calls. |
| `--replication-listen` | `0.0.0.0:30102` | [Standby controllers](#6-run-more-than-one-controller): replicas that copy the leader's state and can take its place. |
| `--admin-listen` | `0.0.0.0:30103` | Health probes and `/metrics`, over HTTP. |

`--identity-as-told` lists the listeners that accept the name a caller gives, with no check.
Use it on a loopback address, or behind a proxy or service mesh that checks callers first.
A listener outside that list refuses calls that need a name unless a client CA enables mutual TLS.
Omit any listener with a client CA from `--identity-as-told`, and give gateways `--grand-central-client-cert-path` and `--grand-central-client-key-path` for mutual TLS.

Each start requires `--spec-file`.

On Kubernetes, [the deployment chart](../../../deploy/helm/smg/README.md#grand-central) can deploy the controller, and its value `router.grandCentralAddress` puts the chart's gateway under one.

## 2. Give the controller its workers

The controller keeps the worker list.
A gateway under it does not register, discover or health-check workers.
There are two ways to fill the list:

- Let the controller discover the workers: start it with `--discovery-provider` set to `kubernetes`, `file`, `slurm` or `consul`.
  Add `--pd-disaggregation` or `--epd-disaggregation` for disaggregated discovery roles.
  [Worker discovery](service.md#worker-discovery) lists each provider's flags.
- Register each worker: call `RegisterWorker` on the control listener.
  Use a gRPC client of your own for registration with [the controller's contract](../contracts/grand_central.proto).
  [The controller's wire test](../tests/controller_cases/decisions.rs) shows the call in Rust.

A controller that starts again has none of the workers it had before.
Its discovery registers each worker again.
A worker that a call registered is gone until a caller registers it again.

A gateway that was connected before the restart keeps the worker list it had.
It decides its requests by itself until the controller's new list has settled.
A request that waits in a hold keeps waiting until then, or until its own wait ends.
A request for a model that still has no worker once the list has settled is refused then.

The list has settled once workers have registered again, none still waits for its health checks, and nothing has changed for 5 seconds.
A worker that discovery registered waits for none: it is ready when its registration ends.
A worker that a call registered is probed at once and is ready as soon as that check passes.
After 120 seconds the list counts as settled in any case.

## 3. Point a gateway at the controller

Add two flags to each gateway's start line:

```text
--grand-central on --grand-central-address 127.0.0.1:30100
```

The address is the controller's gateway listener, as `HOST:PORT`.
The gateway then follows the controller's worker list, and runs the spec that the controller sends it.
Until the first spec arrives, it runs its own spec: the file of `--policy-spec` where it has one, and otherwise [the spec that its own routing flags amount to](run-in-the-gateway.md#what-your-flags-already-mean).
The start waits for no worker list: the gateway keeps dialing the controller for as long as it runs.

Once the gateway has taken its own spec, its start logs one line that names the controller's address and that spec.
With `--policy-spec policy.yaml` the line ends like this:

```text
Grand Central decides in remote mode: this gateway asks the controller at 127.0.0.1:30100, and runs the policy spec policy.yaml until that controller sends its own
```

With routing flags alone it names `the policy spec that the routing settings mean`.
The line is logged once: no such line follows a spec that the controller sends later.

A spec from the controller that the gateway puts in force is logged as `a pushed policy spec is in force`, with the controller's `generation` for it.
One that the gateway refuses is logged as the warning `a pushed policy spec is refused: the spec in force stays`, with that number and the reason.
A pushed spec that the gateway runs already is logged by neither line.

The gateway refuses to start with the address in these cases, among others:

- without `--grand-central on`;
- on a system other than Linux or macOS;
- together with the gateway's own worker URLs: `--worker-urls`, `--encode`, `--prefill` or `--decode`;
- together with `--service-discovery` or `--discovery-provider`;
- together with ZMQ worker settings: `ipc://` or `tcp://` URLs, a ZMQ connection mode, `--zmq-engine-count`, `--decode-zmq-engine-count` or `--zmq-startup-timeout-secs`.

A gateway with `--backend openai`, `--backend anthropic` or `--backend gemini` needs `--enable-igw` to follow a controller.
A gateway that forwards only to one of these providers uses no routing policy.

What else changes on the gateway:

- Adding, changing or removing a worker at the gateway answers 409 `WORKER_CONTROLLER_OWNED`: do it at the controller.
- `/loads` and `/get_loads` answer 409 `LOADS_CONTROLLER_OWNED`: the gateway polls no worker's load.
- `/readiness` answers 503 until the controller's first worker list has arrived.
- The controller can list HTTP or gRPC workers, so the gateway enables IGW at startup to mount routers for both.
  It logs the reason when it enables IGW automatically.
  Native SGLang EPD keeps its own router.
- IGW selects a router by the requested model's worker pools, even on an HTTP-only fleet.
  A `/generate` request can omit `model` when the workers serve exactly one named model.
  With several models, omitting `model` returns 400 `missing_model`.
- The gateway's health check, load and overload settings apply to no worker of the list.
  The controller probes and polls those workers, and the gateway's start logs a warning that names each such setting it was given.
- Give those settings to the controller.
  The controller takes `--load-monitor-interval`, `--load-monitor-interval-ms`, `--worker-overload-waiting-requests` and `--worker-overload-token-usage`, under the gateway's own names.
  A worker that a call registers states its health check settings in that call.
- The gateway's circuit breaker still applies to each worker of the list.
  When the controller answers with a worker that this breaker refuses, the gateway skips that worker.
  Where another worker can serve, it tells the controller, which stops giving it that worker while the breaker stays open.
- Under mutual TLS, the gateway's name is its client certificate subject; otherwise `<HOSTNAME>-<port>` (or a random name with no `HOSTNAME`).
  It logs the name once at its start.
- Two gateways with one name—including replicas sharing one client certificate subject—keep ending each other's connection to the controller.
- Run one live gateway under a name: with a second one, the controller can lose count of the requests that the first still runs.

By default the gateway connects to the controller without TLS.
With `--grand-central-ca-cert-path PATH` it uses TLS: it trusts only that root certificate, and checks the controller's certificate against the address's host.
Start the controller with `--tls-cert` and `--tls-key` in that case, and add `--gateway-client-ca` with gateway `--grand-central-client-cert-path` and `--grand-central-client-key-path` for mutual TLS.
List the gateway listener in `--identity-as-told` only when it has no `--gateway-client-ca`.

### Move a running gateway under the controller

A gateway under the controller has no worker until the controller's list arrives, so move in this order:

1. Start the controller with the spec that the gateway runs, and give it the gateway's workers: [step 1](#1-build-and-start-the-controller) and [step 2](#2-give-the-controller-its-workers).
   A gateway that ran `--policy-spec FILE` gives the controller that file, and one that ran routing flags alone prints its spec with `--print-policy-spec`.
2. The controller's start refuses a spec that it cannot run.
   To check a spec against a running controller without changing it, [preview the edit](#5-change-the-spec) with `smg spec`.
3. Restart one gateway with the two flags, and without its worker URLs, its discovery flags and `--enable-mesh`.
   Its `--policy-spec` may stay: the gateway runs that file until the controller's first spec arrives.
4. Send that gateway requests once its `/readiness` answers 200.
   Until the controller's first worker list has arrived it answers 503, with the reason `no worker list from the controller yet (--grand-central-address)`.
5. Move the next gateway the same way.

### Take a gateway out again

Restart the gateway without `--grand-central-address` and `--grand-central-ca-cert-path`, and with its own worker URLs or discovery flags again.
It then registers, checks and polls its workers itself, and runs its own spec from its start.

## 4. What the gateway still decides by itself

The gateway asks the controller for the worker of a single request, and for the workers of a request that several workers serve together.
A *pair* is such a request: one worker reads the prompt (prefill) and another writes the answer (decode).
[Prefill-decode and encode](prefill-decode-and-encode.md) explains pairs.
The gateway waits up to 5 ms for each answer by default.
Set `--grand-central-answer-wait-ms` on the command line or `grand_central_answer_wait_ms` in the gateway configuration to a whole number from 1 to 50.

Watch `smg_policy_placed_without_controller_total{reason="late"}` for requests the gateway sends after the wait expires.
The gateway uses its own policy in the following cases.

| Case | What the gateway does |
|---|---|
| It has no connection to the controller | Its own engine decides, over the worker list it has. |
| No answer comes in time | Its own engine decides. |
| The answer gives workers, and the gateway can send to none of them | Its own engine decides. |
| The controller answers `Busy`: it decided nothing | Its own engine decides. |

A refusal by the controller is the request's answer: the gateway refuses the request too, and decides nothing by itself.

A request that the spec holds in a queue is the exception, to the wait and to the table.
[Holds under the controller](#holds-under-the-controller) describes it.
For a few kinds of request the gateway never asks the controller.
[A gateway that calls the service](service.md#a-gateway-that-calls-the-service) lists them, route by route.

## 5. Change the spec

Edit the watched `--spec-file` to change or roll back the policy spec.
Use the Rust `smg` executable with the controller's **control** listener to read the running spec or run a dry run.
The Python launcher supports only `launch` and `serve`.

Each replica reports its own running spec, if it has one.
Send dry-run previews to the leader.
The controller refuses enforce writes, audit writes and rollbacks with `UNIMPLEMENTED`.

Enable `--identity-as-told control` only on loopback or behind a service that verifies callers.
Anyone who can reach that listener can claim the name in `--principal`.

Build the client from the repository root and set the listener and principal for the examples.
For HTTPS, use an `https://` URL and add `--ca-cert FILE` before the verb.
The PEM file must contain at least one usable root certificate and be at most 1 MiB.

```sh
cargo build --release --locked -p smg --bin smg
smg_spec() { target/release/smg spec --controller http://127.0.0.1:30101 --principal operator "$@"; }
```

Read the current spec with `smg_spec get > current.yaml`.
`get` writes the original document alone to stdout.
Set `digest` to the full `sha256:…` value that `get` prints on stderr alongside the generation, format and gateway replies.
Save your changes in `edited.yaml` and preview them against the leader before updating `--spec-file`.
Omit `generation` so the controller can assign the next number when the file updates.

```sh
smg_spec apply edited.yaml --dry-run
smg_spec apply edited.yaml --dry-run --expected-digest "$digest"
```

A dry run accepts up to 128 KiB of YAML or, for a file with a `.json` extension, JSON.
If the filename starts with a dash, put it after `--`, as in `smg_spec apply --dry-run -- -policy.yaml`.

The preview reserves no generation and changes nothing.
A stale digest or invalid edit prints the reason on stderr and leaves the running generation unchanged.
Each validation issue takes one line, with control characters escaped.

The command exits 0 on success, 1 on refusal or transport failure and 2 on usage errors.
[Updating a spec](guarantees.md#updating-a-spec) describes the calls and their modes.

With a spec file, replace the file in one step: rename a new file over the old one, or swap a link as a mounted ConfigMap does.
The controller reads a changed file once it has stood still for a second, so it reads no file half written.

To go back to an older spec, write the older spec to the file with no `generation` line, or with a number above the running one.
A file that states a number under the running one is rejected as stale, and one that states the running number with changed content is rejected too.
The controller's `smg_policy_spec_generation` shows the running number.

The controller sends its running spec to each gateway that follows it.
A gateway checks that spec with the validator and the stages it checks its own spec with at its start.
A spec from the controller skips two of the start's checks: the refusal of a profile whose name begins with `audit/`, and the rule on the spec's `overload` blocks.
A controller keeps that prefix for the profiles of an [audit](guarantees.md#an-audit).

A spec that passes takes effect on the gateway's own engine.
A spec that fails changes nothing there: the gateway keeps the spec it ran, and the controller receives the refusal.

To confirm that each gateway took a new spec, run `smg_spec get` against the leader.
Each reply on stderr gives the gateway name, generation, acceptance and any error.
A gateway that answered nothing has no row.
Each gateway's own page shows it too: its `smg_policy_spec_apply_total{result}` rises under `applied` where it took a pushed spec, and under `rejected` where it refused one ([Watch it](watch-it.md#what-to-alert-on)).

## 6. Run more than one controller

Several controllers can run as replicas: one of them leads and decides, and the others are standbys.
They elect the leader over a *lease*, a lock that one replica holds at a time.
With no lease flag a controller runs alone and leads itself.

On each gateway, list the replicas' gateway listeners in the order to try them, as in `--grand-central-address gc-a:30100,gc-b:30100`.
An empty or invalid entry prevents the gateway from starting.
If a connection fails or a session ends, the gateway waits and tries the next address, starting over after the last.
It follows up to two redirects in a row without waiting or losing its place in the list.
[The leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) explains what the new leader restores.

| Flag | What it does |
|---|---|
| `--lease-file` | Elects a leader over a file, for the replicas on one host. |
| `--lease-name` | Elects a leader over a Kubernetes `Lease`. It needs the `kubernetes` feature. |
| `--advertise-address` | This replica's address as others dial it. A lease flag needs it when the gateway listener listens on every address, as `0.0.0.0` does. |

To copy the leader's workers and spec generations, set `--replication-listen` to the same nonzero port on every replica.
Choose how the leader identifies each standby.

- For mutual TLS, set `--tls-cert`, `--tls-key` and `--replication-client-ca` on each replica.
  Use a dedicated CA and certificates valid for client and server authentication.
  Include the advertised host and exact, case-sensitive `--controller-id` in the subject alternative names.
  Omit `replication` from `--identity-as-told`.
- For plaintext, list `replication` in `--identity-as-told`.
  Only let the replicas reach that port because the leader accepts the name each caller gives.

When upgrading from a leader that cannot identify standbys by certificate, roll out TLS in two steps.
Even with a client CA, that leader rejects `Replicate` with `UNAUTHENTICATED` and a standby trying to sync stays unready.
For the first step, advertise a host whose name or IP differs from the controller ID.

1. Deploy the new binary and CA with certificates naming the advertised hosts but omitting the controller IDs.
   Replicas accept standbys without dialing and report `smg_grand_central_replication_off` as 1.
   After takeover, register manually added workers again.
2. Once every replica runs the new binary, restart each with a certificate that also names its controller ID.
   Check that `smg_grand_central_replication_off` reads 0 and `smg_grand_central_replication_synced` reads 1 on each standby.

Give every replica the same spec file: a replica that leads applies its own file.
Change the standbys' files first and the leader's last: a standby that starts with an older file than its leader's brings the old spec back when it takes the lead.

## 7. Watch it

The admin listener serves `/liveness`, `/health`, `/readiness`, `/version` and `/metrics`.
`/readiness` answers 200 for a leader and for a ready standby, and 503 otherwise.
[Watch it](watch-it.md) lists the controller's series and what to alert on.

To read why a request went to a worker, ask the program that decided it:

- The controller's `Explain` call, on the control listener, reads a decision that the controller kept.
  The call needs the gateway's name and the request's id.
- The gateway's `/policy/explain/{id}` reads only the decisions of the gateway's own engine.
  For a request with no decision there it answers 404, and under a controller that answer ends with the gateway's name.

Each of the two keeps decisions only under a spec that sets `explain.sample`: under `sample: N` it keeps one decision in every N.
[Under a controller](watch-it.md#under-a-controller) has the details of both.

## Rate limits under the controller

A policy spec can set *rate limits*: budgets of requests or tokens a minute, for each tenant or for all tenants together.
They work in remote mode.
The controller keeps one count for all its gateways together, and charges each request that it decides.
A gateway's own engine charges the requests that the gateway decides by itself.
A limit by tenant counts each request under the tenant id that its gateway states, so give every gateway the same API keys, `--trust-tenant-header` and `--tenant-header-name`.

A budget for one kind of token works there too, for each request that the controller decides.

The spec's `share` is the part of each budget that one gateway may hand out by itself.
The controller ignores `share`: its budget is the limit's full amount.
Under `auto`, the default, a gateway that runs the controller's spec divides each budget by the controller's last count of gateways.
Until a gateway's first count its part is 0, and its `/readiness` answers 503: [The controller does not answer](what-breaks-when-a-part-fails.md#the-controller-does-not-answer) has the rest.
Where the spec writes a number, set it to one over the number of gateways.

A tenant's sustained rate is then at most two budgets a minute: the controller's and the gateways' together.
That is a rate, not a cap on one minute's spend.
Each budget's bucket starts full: `burst_s` seconds of its amount, a minute's by default, so one minute can spend up to twice its amount.
With no `burst_s` written, one minute can take four budgets.
Requests over one gateway's part can raise it: each gateway passes one of up to the limit's amount.

When both replicas support it, [replication](guarantees.md#replication) copies rate-limit spending about once a second.
A promoted standby keeps the last spending it received, with the usual refill.
A burst after the last copy can pass again, adding up to one more bucket.

The controller and the gateway can both charge a request when the answer arrives after the gateway's wait expires.

[Several gateways](rate-limit-tenants.md#several-gateways) has the rules next to a worked spec, and [the rate limit](rate-limit.md) is the design.

## Holds under the controller

A policy spec can also *hold* low-priority requests in a queue while the workers are busy.
An admission of the spec with a written `scheduler` does that: [Admissions](policy-spec.md#admissions) has its fields.
Holds work in remote mode.
The controller keeps one queue for all its gateways together, and judges the workers' load once for all of them.
The gateway sends the [priority number](policy-spec.md#tenants) its request asks for, and the controller applies its own spec's cap and counts the cut.

A gateway whose priority scheduler is on (`--priority-scheduler-enabled`) cannot hold requests for a spec: that scheduler is the gateway's own queue by priority.
It refuses a spec with a written `scheduler`, at its start and when the controller sends one.

- A held request waits at its gateway with a *ticket* from the controller: its place in the queue.
  When the ticket's turn comes, the gateway asks the controller again, with the ticket.
- If the ticket has more time left than the configured wait, the gateway waits that long for the answer.
  With no answer the request keeps its ticket, and the gateway asks again.
- When its first question gets no answer, the gateway does not decide by itself a request whose priority its own spec holds.
  It holds the request on its own ticket, waits for that answer, and asks again where no question is out, until the ticket's wait ends.
- A gateway holds at most one request fewer than its active in-flight limit (`--max-concurrent-requests`, tracking the automatic bound under negative values, default `-1`).
  Negative values (default `-1`) disable both while a pushed `scheduler` holds requests.
  A request over that count gets a 429 `policy_hold_full` at once, with the header `Retry-After: 1`.
- A gateway's admission metrics count a request held on the gateway's own ticket as `held`.
  The controller counts that request once for each question it is sent.
  [Admissions](metrics.md#admissions) lists the series.

[Under a controller](admission.md#under-a-controller) is the full design, with what a change of leader does to a held request.

## Upgrade controllers and gateways

In a rolling upgrade, upgrade the controllers first and the gateways second.
With several controller replicas, upgrade the standbys first and the leader last.
From v1.16 or earlier, upgrade every controller and gateway together instead: [When a gateway meets a new leader](guarantees.md#when-a-gateway-meets-a-new-leader) has the steps.

Before upgrading the first controller, remove any key the new release refuses from `--spec-file` and each gateway's `--policy-spec`, and end any open audit.
[A compare profile](policy-spec.md#a-compare-profile) has the steps for v1.18 `shadow`.
Wait until every gateway runs the new release before adding new spec fields to `--spec-file`.

A new gateway can ask for fields or features that only a new controller knows.
An older gateway goes on as before against a newer controller.
Each controller accepts its own wire protocol version and the preceding one (currently 3 and 4), and picks the newest version both speak.
On an older session, a newer gateway withholds features the older controller does not read, such as a request's copy ask.
Upgrade one protocol step at a time: a gateway speaking only an earlier version outside that window is refused with `FAILED_PRECONDITION`.

While controllers run the new build and gateways still run the older one, you will see:

- The controller logs `peer and controller settings differ` for each older peer that sends a settings digest and raises `smg_grand_central_settings_mismatches`.
  `/readiness` includes `settings_mismatches` while still answering 200, and every session stays open.
- If a pushed spec uses a field an older gateway does not know, that gateway keeps its running spec and replies with a rejected `SpecAck`.
  Its session stays open, and the controller keeps deciding for it.
- As each gateway upgrades and reconnects, `smg_grand_central_settings_mismatches` returns to 0.

To roll back, reverse the order: downgrade the gateways first, then the controllers.
If you added spec fields that the older release does not read, remove them from `--spec-file` and each gateway's `--policy-spec` before downgrading.
Downgrading the gateways while the newer controller still runs keeps every session compatible during the rollback.
With several controller replicas, downgrade the standbys first and the leader last.
To roll back to v1.16 or earlier, stop every gateway and controller and clear the lease as [When a gateway meets a new leader](guarantees.md#when-a-gateway-meets-a-new-leader) describes.

## What remote mode cannot do yet

| What | Today |
|---|---|
| Keep the record of sent prefixes through a change of leader | A standby that takes the lead starts with an empty record. |
| Present a client certificate or an API key to a worker | A gateway presents neither to a worker of the controller's list. |
| Reserve the lease for a named successor | Other standbys that read the name check again after one renew period. If unsynced, they wait two renew periods from their first sight of the release. |
| Reach a worker over ZMQ | The gateway refuses `--grand-central-address` beside ZMQ settings, and the controller refuses ZMQ workers. That wire is host-local to one gateway. |
| Speak HTTP/2 over clear text to a worker registered by a control call | The gateway dials it over HTTP/1.1, also under `--upstream-http2`. Under that flag a clear-text HTTP worker that discovery found is dialed over HTTP/2 where it answered HTTP/2. |
| Keep a worker's count of failed health probes through a change of leader | A new leader counts from nothing. |
| Send the controller a gateway's liveness veto of a worker | Under a controller the gateway runs no liveness check. It sends its circuit breaker's veto alone. |
| Route to a gRPC engine requiring an API key | Discovery cannot share the key with gateways. It refuses the registration. A worker registered through `RegisterWorker` gets no key, including for cache events. |
| Write or roll back a spec by gRPC call | The controller serves reads and dry runs only. Edit `--spec-file` to change the spec. |
| Ask the controller with a prompt as raw text | The controller answers `Busy`, and an SMG gateway sends hashes of the prompt in its place. |

[The reference](../REFERENCE.md#what-is-not-built-yet) describes the cases that are not built yet or not planned, and what the build does in each.
