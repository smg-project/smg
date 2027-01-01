# Run the service

Grand Central's standalone service is one binary.
A gateway you host asks it for a worker over gRPC.
With no controller, the stock gateway decides in its own process.
Under `--grand-central-address` the gateway follows the service's worker list, and runs the policy spec that the service pushes.
It asks the service for a single request's worker, for a pair's two workers, and for an encode request's pair with its encoders.

A gateway that asks the service runs in *remote mode*.
Remote mode is a preview in this release.
It works as these pages say, within the limits they list, and its behaviour and its wire may still change in a later release.
[What remote mode cannot do yet](run-as-a-service.md#what-remote-mode-cannot-do-yet) and [What works where](what-works-where.md) list the limits.

This page covers its flags, its worker discovery, a controller of your own, the calls it serves and the client a host calls it with.

[Run Grand Central as a service](run-as-a-service.md) has the operator's steps.
[Embed the engine](embedding.md) covers a host that decides in its own process.

## Start the service

Build from a checkout with `protoc` available.
The service feature uses the worker protocol files from the checkout.

- The stock binary requires the `controller` feature, which enables `worker-host`.

- Without `controller`, cargo builds no binary and says nothing.

Save a policy spec as `policy.yaml`, then run the following from the checkout root.
The [reference's first spec](../REFERENCE.md#first-decision) will do.

```sh
cargo build --release --locked -p smg-grand-central --features controller
target/release/smg-grand-central --controller-id controller-0 --spec-file policy.yaml \
  --gateway-listen 127.0.0.1:30100 --control-listen 127.0.0.1:30101 \
  --replication-listen 127.0.0.1:30102 --admin-listen 127.0.0.1:30103 \
  --identity-as-told gateway,control
```

Then use the service:

- Register workers with `RegisterWorker` on the control listener through a gRPC client of your own.
  The call takes a `RegisterWorkerRequest` of [the contract](../contracts/grand_central.proto): under `spec` the worker's `url`, its `wire` and `role` (a first registration states both), its `models` and its `health_policy`.

- A registration's `spec.health_policy` sets its probes, and one left unset takes the controller's defaults: see [Probes](worker-rows.md#probes).

- A registered worker whose checks are on is probed at once and is ready as soon as that first check passes, whatever its `success_threshold`.
  One whose checks are off (`disabled`) is ready at its registration.

- Use `Session` and `Decide` on the gateway listener to ask for a worker.

- The service returns targets and leases for the caller to dispatch and report.

- [The controller's wire test](../tests/controller_cases/decisions.rs) is a complete local example of registration and the decision stream.

- The [deployment chart](../../../deploy/helm/smg/README.md#grand-central) mounts `grandCentral.spec` as a watched spec file.

The tables below list the flags by purpose.
[Worker discovery](#worker-discovery) has its own flags.

### The spec and the controller's name

| Flag | Default | Effect |
|---|---|---|
| `--help`, `--version` | none | Show help or the version, and exit. |
| `--controller-id` | the value of `HOSTNAME` | The controller's name. Use letters, digits, `.`, `_` and `-`. |
| `--spec-file` | none (required) | The policy spec as a watched YAML or JSON file. |

Pass `--spec-file` on every start.

- A controller that holds no spec yet answers each request `Busy` with an unspecified reason.
  The request's gateway decides it, or holds it and asks again.
  `smg_grand_central_decide_no_decision_total{cause="document_awaited"}` counts those answers.

### Listeners

| Flag | Default | Effect |
|---|---|---|
| `--gateway-listen` | `0.0.0.0:30100` | The gateway scope: gateways' sessions, decisions, worker list and `FlushWorkerCache`. |
| `--control-listen` | `0.0.0.0:30101` | The control scope: worker registration, snapshots, explain, the spec's calls and a step-down, for operators. |
| `--replication-listen` | `0.0.0.0:30102` | The replication scope: standby controllers. |
| `--admin-listen` | `0.0.0.0:30103` | Probes and `/metrics`, over HTTP. |
| `--identity-as-told` | empty | Listener names among `gateway`, `control` and `replication`, separated by commas. |

- By default the four listeners bind every IPv4 address.

- A listener named by `--identity-as-told` accepts one `x-smg-principal` value as the caller's identity.
  Use it on loopback or behind a trusted proxy.

- The [table of calls](#the-calls) names each scope's calls.

### TLS and identity

| Flag | Default | Effect |
|---|---|---|
| `--tls-cert`, `--tls-key` | none | The PEM server chain and its key, for the gRPC listeners. Give the two together. |
| `--gateway-client-ca`, `--control-client-ca`, `--replication-client-ca` | none | A PEM client CA for one scope. A standby also uses the replication CA to verify the leader. |

- A listener with a client CA requires mutual TLS and refuses `--identity-as-told`.
- It admits every principal-gated call under the certificate subject (`METHOD_MTLS`: sole URI SAN, else sole non-wildcard DNS SAN, else sole CN).
- `Replicate` matches the peer certificate against the replica id; a listener without a client CA requires `--identity-as-told` for principal-gated calls.
- A stated or certificate-derived subject is a visible ASCII token of at most 253 bytes without commas.
- The service checks the scope before the principal.

### Leader election

| Flag | Default | Effect |
|---|---|---|
| `--lease-file` | none | A file lease, for replicas on one host. Its parent directory must exist. |
| `--lease-name` | none | A named `Lease`. It needs the `kubernetes` feature. |
| `--lease-namespace` | the client's namespace | The namespace of the named `Lease`. It needs `--lease-name`. |
| `--advertise-address` | the gateway listener's address, unless that is a wildcard | A dialable host or host:port. A bare host uses the gateway port. |
| `--lease-duration-ms` | 3000 | Milliseconds a follower sees a lease stand unrenewed before it takes it. One out of sync with its leader waits two renew periods more. |
| `--lease-renew-deadline-ms` | 2000 | Milliseconds a leader serves on, counted from the start of its last renewal. Past them it fences itself. |
| `--lease-renew-period-ms` | 1000 | Milliseconds between two renewals of the leader, and between two looks of a follower. |

- With no lease flag the lease is local to the process.

- A restarted controller has none of its earlier worker rows.
  Its discovery registers each worker again, ready at the end of that registration.
  A worker that a `RegisterWorker` call registered is gone until a caller registers it again.

- A gateway that followed the run before keeps the worker list it held until the new run's list is proven, 120 seconds at most, and decides its requests itself meanwhile.
  [What each call does](#what-each-call-does) says how, under `WatchWorkers`.
  A request it holds on a ticket asks again instead.

- The leader then logs `the list of workers is proven: a held watch is told to start again` at info, with `settled` false where 120 seconds ran out.

- The new run restores that gateway's leases and pins on the workers it has registered again, by the keys that the pages behind its `Hello` list (`HelloPage`).
  [When a gateway meets a new leader](guarantees.md#when-a-gateway-meets-a-new-leader) has the rules.

- A standby under a shared lease keeps the worker rows and statuses it has replicated when its leader restarts.
  Its `smg_grand_central_replication_synced` drops to 0 once its last frame is older than the sync bound, or at once when the lease names another take.

- The two shared lease types, the file and the named `Lease`, are exclusive.

- A shared lease requires `--advertise-address` when the gateway listener binds a wildcard address.

- The duration must exceed the deadline, which must exceed the positive period.

- A named `Lease` takes a duration of whole seconds.

### Load monitoring

| Flag | Default | Effect |
|---|---|---|
| `--load-monitor-interval` | 10 | Whole seconds between load polls, 1 at the least. A worker's stream report younger than the interval in force replaces a poll. |
| `--load-monitor-interval-ms` | none | Milliseconds between load polls, 100 at the least. When set it is the interval, and `--load-monitor-interval` is not read for it. |
| `--worker-overload-waiting-requests` | 8 | A default overload threshold: a count of queued requests, from 1. |
| `--worker-overload-token-usage` | 0.8 | A default overload threshold: a KV usage above 0 and at most 1. |

- The two interval flags are the gateway's flags of the same names.
  With both typed the milliseconds are the interval, and a zero of either is refused.
  Under an interval shorter than a worker's stream reports, the worker is polled between its reports.

- The two overload flags are the gateway's flags of the same names.

- They are the default thresholds of an engine's worker.
  A threshold that a worker's registration states wins over these defaults.
  `GetSnapshot`'s `SLICE_WORKERS` shows each row's own thresholds under `overload`; a field left unset there takes these flags, except on a worker of the `external` runtime, which takes no default.

- A spec whose bindings all say `overload.enabled: false` switches the defaults off.
  A mixed spec with pair load limits and a bare `single` binding switches them off for `single` workers while pair roles keep them.
  See [Overload](policy-spec.md#overload).

- A count over 2^63 - 1 is refused.

- A worker of the `external` runtime takes no default.

- Start every replica with the same two: each judges by its own while it leads.

### Shutdown, threads and logs

| Flag | Default | Effect |
|---|---|---|
| `--shutdown-settle-secs` | 5 | The settle window, in seconds. At most half of the grace period. |
| `--shutdown-grace-period-secs` | 30 | The grace period, in seconds. It is positive and includes the settle window. |
| `--decide-shards` | available parallelism, at most 8 | From 1 to 256. Each model maps to one shard with room for up to 1,024 jobs, bounded by each request's budget. |
| `--runtime-worker-threads` | the async runtime's default | From 1 to 4096 when set. |
| `--log-level` | `info` | Also accepts `debug`, `warn` and `error`. |
| `--log-json` | off | Write logs as JSON. Text output is the default. |

- At a shutdown `/readiness` answers 503 at once; the listeners take calls for `--shutdown-settle-secs` more, then close within the grace period.

- A shard of `--decide-shards` answers `Busy` (`queue_depth`) when its 1,024-job queue is full, or when backlog reaches half the request's remaining budget at measured decision time.
  The gateway then decides the request, or holds it and asks again.

- Past 128 jobs in the shard that half is at most 2.5 ms.
  A non-mirror request (`DecideRequest.mirror` unset) repeating an unanswered ask (`again`) is refused only by a full queue.

- `RUST_LOG` can set the log filter.

- `NO_COLOR`, `FORCE_COLOR` and `CLICOLOR_FORCE` control text color, with force taking precedence.

### What a start refuses

Startup refuses these, among others:

- missing or duplicate scopes;

- duplicate listener names;

- two listeners on overlapping addresses, the admin listener among them, unless the port is 0;

- unusable TLS material;

- lease timings out of order;

- an advertised address that is the wildcard, or whose port is no number from 1 to 65535;

- an advertised host that is empty, or that is no IP address and has a character outside ASCII letters, digits, `.`, `-` and `_`;

- an advertised host that is no IP address and whose last label is a number, like `10.1` or `0xcafe`.

The last label is read with one closing dot set aside.
It is a number in two forms.
One is one or more digits and nothing else.
The other is `0x`, in either case, and then hexadecimal digits or none.
Every other host that is no IP address is taken as given, one with an empty label among them.

[Flags](../src/service/controller/run.rs) · [Listener configuration](../src/service/controller/config.rs)

## Worker discovery

A controller built with the `discovery` feature looks for its workers by itself.
The replica that leads registers each worker a pass finds, and removes each one its source lists no more.
The stock image builds the feature.
A build from a checkout leaves it off by default:

```sh
cargo build --release --locked -p smg-grand-central --features discovery
```

The binary then takes the gateway's worker discovery flags, under the same names and with the same defaults.
`--discovery-provider` selects one of `kubernetes`, `file`, `slurm` and `consul`.
`--service-discovery` still selects Kubernetes.

### Flags of every provider

| Flag | Default | Effect |
|---|---|---|
| `--discovery-provider` | unset | One of `kubernetes`, `file`, `slurm` and `consul`. With neither this nor `--service-discovery`, the controller runs no provider. |
| `--service-discovery` | off | The older spelling of `--discovery-provider kubernetes`. Give one of the two, not both. |
| `--discovery-check-interval-secs` | 30 | Seconds between periodic passes, positive and at most 31,536,000: one year. Failed starts retry after it. The second pass over found rows' cache-event word runs after it too. |
| `--worker-startup-timeout-secs` | 1800 | Seconds a found worker that is still starting is polled before its registration fails, positive. |
| `--worker-startup-delay` | 0 | Seconds a found worker is left alone before its first startup check, at most 31,536,000: one year. |
| `--worker-startup-check-interval` | 30 | Seconds between two startup checks of a found worker, positive and at most 31,536,000: one year. |
| `--api-key`, `--api-key-file` | `SMG_API_KEY`, `SMG_API_KEY_FILE` | The key the controller calls discovered workers with, or a file that holds it alone: see [the worker key](#the-worker-key). |
| `--client-cert-path`, `--client-key-path`, `--ca-cert-paths` | none | A client certificate, its key and CA certificates, as PEM files, for the dial of discovered workers: see [the client identity](#the-client-identity). |
| `--pd-disaggregation`, `--epd-disaggregation` | off | Enable prefill-decode or encode-prefill-decode worker roles for discovery. Give one of the two, not both. |

- The check interval is refused with no provider.
  So are the role flags, a key flag, a flag of the client identity and each of the three startup flags.

- The file and Consul providers refuse a record outside the selected roles.
  Slurm refuses job names that do not fit them.

### Kubernetes

| Flag | Default | Effect |
|---|---|---|
| `--selector` | none | The label selector of regular worker pods, as `key=value`. |
| `--encode-selector`, `--prefill-selector`, `--decode-selector` | none | The label selectors of encode, prefill and decode pods, as `key=value`. |
| `--service-discovery-port` | 80 | The port of a discovered pod that has no `smg.ai/worker-ports` annotation. |
| `--service-discovery-namespace` | every namespace | The namespace to watch. |
| `--model-id-from` | none | A source of a worker's model id in pod metadata: `namespace`, `label:<key>` or `annotation:<key>`. |
| `--kv-connector-annotation` | `smg.ai/kv-connector` | The pod annotation that names a worker's KV connector. |
| `--kv-engine-id-annotation` | `smg.ai/kv-engine-id` | The pod annotation that names a worker's engine ids. |
| `--pairing-protocol-label` | `smg.ai/pairing-protocol` | The pod label that names a worker's prefill/decode pairing protocol. |

A prefill and a decode that both name a protocol pair only when the two are equal, under `lenient` and `strict`.

### File, Slurm and Consul

| Flag | Default | Effect |
|---|---|---|
| `--discovery-file` | none | File: the JSON manifest that lists the workers. It may be created after startup. |
| `--slurm-job-name`, `--slurm-encode-job-name`, `--slurm-prefill-job-name`, `--slurm-decode-job-name` | none | Slurm: the job names whose nodes are regular, encode, prefill and decode workers. Each can be given more than once. |
| `--slurm-port` | none | Slurm: the inference port on every node of a discovered job. |
| `--slurm-bootstrap-port` | none | Slurm: the bootstrap port of discovered encode and prefill workers. |
| `--slurm-user` | the user the controller runs as | Slurm: discover this user's jobs. |
| `--slurm-account`, `--slurm-partition` | none | Slurm: discover only the jobs of this account or partition. |
| `--consul-service` | none | Consul: the service whose instances with passing health checks are the workers. |
| `--consul-address` | `CONSUL_HTTP_ADDR`, else 127.0.0.1:8500 | Consul: the HTTP API address. |
| `--consul-datacenter` | the agent's own | Consul: the datacenter. |

`--discovery-file` is required with `file`, and `--consul-service` with `consul`.
`slurm` requires `--slurm-port` and at least one job name.

```sh
target/release/smg-grand-central --controller-id controller-0 --spec-file policy.yaml \
  --discovery-provider file --discovery-file /etc/smg/workers.json
```

The Slurm provider runs `squeue` and `scontrol`.
The stock image holds neither command, so the provider cannot start there: run it from an image that adds the Slurm client commands.

### Who runs the provider

- The replica that leads runs the provider.
  A standby runs none.

- The provider stops when the replica loses the lead, when its lease runs out, and at shutdown.
  The next leader starts its own.

- A provider that cannot start is logged as an error and tried again after the check interval.
  So is a provider that ends by itself.

### How the settings are checked

- A Slurm or Consul flag, `--discovery-file`, or a Kubernetes selector flag given with another provider or with none is refused at the start.
  Refusals of `--encode-selector`, `--prefill-selector`, and `--decode-selector` outside Kubernetes point to `--pd-disaggregation` or `--epd-disaggregation`.
  The other Kubernetes flags are not, and do nothing under another provider.

- Under Kubernetes, `--selector` is refused beside `--pd-disaggregation`, `--epd-disaggregation`, `--prefill-selector`, or `--decode-selector`.
  `--encode-selector` is refused beside `--pd-disaggregation`, or alone (without `--epd-disaggregation`, `--prefill-selector`, or `--decode-selector`), with or without `--selector`.

- A selector that is not `key=value` is refused under Kubernetes, and a malformed `--model-id-from` is refused under any start.

- The controller checks discovery settings with the gateway's own checks, for the roles its flags, selectors and job names select.
  It refuses bad settings at the start.

- A refusal of settings that do not fit the roles names `--discovery-provider`.
  It says that the roles follow `--pd-disaggregation`, `--epd-disaggregation`, or the selectors and job names given.

- A Slurm bootstrap port with no encode or prefill job name is refused that way.
  So is a Slurm job name given for two roles.

### The worker key

- The controller reads a key for discovered workers from `--api-key` or `SMG_API_KEY`, or from a file named by `--api-key-file` or `SMG_API_KEY_FILE`.

- Each flag beats its own variable.
  A key and a key file together are refused, from any source.
  The key never prints.

- The key is read only when a provider is selected.
  A key flag with no provider is refused.

- The controller sends the key on registration reads, health probes and load polls for discovered HTTP workers.
  Use an explicit `https://` URL to protect the key in transit.

- For gRPC, only explicit `grpc://` URLs carry keys, in clear text.
  Registration rejects keys invalid in gRPC headers.
  Following gateways lack the discovery key, so the controller refuses keyed gRPC registrations.
  Register these workers on a standalone gateway.
  Workers added by `RegisterWorker` receive no key.

- The key stays in the process.
  No row, log, watch, snapshot or replication frame holds it.

- Start every replica with the same key for discovered workers.
  A new leader uses its own key for existing discovered HTTP workers and gRPC workers originally discovered at explicit `grpc://` URLs.

- A replica started with no key, or with another, calls found workers with what it holds, and an engine that asks for the key refuses those calls.
  Such a replica cannot register new workers that require the key.

### The client identity

- `--client-cert-path` and `--client-key-path` name a client certificate and its key, as PEM files.
  They come together: one alone is refused.

- `--ca-cert-paths` names CA certificates, as PEM files.
  It takes several paths, and the flag repeats.

- The files are read once, at the start, and only when a provider is selected.
  A flag of them with no provider is refused.

- A file that cannot be read and an empty one are refused at the start, under the flag that names the file, with its path.
  No PEM prints.

- A CA file is held to its kind there.
  One that holds no certificate, or a certificate that does not read, is refused under `--ca-cert-paths` with its path.

- A certificate and a key that make no identity are refused at the start, under `--client-cert-path`.

- The controller dials every worker its discovery finds over HTTP with them.
  It presents the certificate, and it verifies the worker's certificate against the CAs beside the roots of the host's trust store.

- A registration's dials carry them, and so do the health probes and the load polls behind it.
  A gRPC worker's channel is clear text and takes neither.
  A worker that a `RegisterWorker` call registered is dialed without them.

- Start every replica with the same files, as with the worker key.
  A standby builds the object of each found worker's row with a client that holds what its own start gave.

- A replica started without them dials found workers without them.
  A worker that requires mTLS refuses those dials: while such a replica leads, the probes of those workers fail and no new one is registered.

### What a pass writes

- A registration runs a gateway's registration steps on the worker.
  It then writes the worker's row as provider `discovery`, under the term the replica leads.

- That write leaves the row ready, as a gateway's registration leaves its worker: the job dialed the worker and read its models.
  The probes judge the row from there.
  [Probes](worker-rows.md#probes) says which rows the write readies.

- A registration whose read of the engine came back with nothing writes no row where a call of that read failed.
  The next periodic pass asks it again, `--discovery-check-interval-secs` apart.
  An engine that has no such call is registered as it was read.

- Where that call fails for good, the worker is never registered and serves nothing.
  Each pass's registration job fails, and the log says so at WARN with the worker's address and `no row is written`.

- A removal marks the row draining, waits the worker's drain window and takes the row out.

- A replica that does not lead runs no pass.
  A write is refused where the replica does not lead when it is made, and what its job wrote before stays: a drain, or a registration's earlier ranks.

- A registration waits for a worker that is still starting as a gateway's does, under the gateway's three flags: `--worker-startup-timeout-secs`, `--worker-startup-delay` and `--worker-startup-check-interval`.
  With none of them it takes a gateway's defaults: no delay, 30 seconds between two probes, and a timeout of 1800 seconds.

- A timeout or a check interval of 0 is refused at the start, under its flag.
  A delay of 0 probes a found worker at once.

- A delay or a check interval over one year, 31,536,000 seconds, is refused at the start too, under its flag.
  A gateway takes such a value under the same flag: the controller differs from it there.
  The timeout keeps its range.

- A registration still running 30 seconds past its timeout and delay is cancelled, where a gateway's discovery lets its run finish.
  A short timeout can therefore end ahead of three attempts.
  Where a returning instance still stands, the source's next pass asks again.

- A registration probes clear-text HTTP workers (`http://` or bare) over HTTP/2 by prior knowledge beside HTTP/1.1.
  The row states HTTP/2 where both answered; no flag turns this probe off.
  It refuses an HTTP/2-only worker: controller health checks and gateways without `--upstream-http2` dial HTTP/1.1.

- At a bare address the controller probes HTTP/2, HTTP/1.1 and gRPC.
  A gRPC server's answer is refused on the HTTP probes by its gRPC headers.

- A registration's own reads of a worker follow the version its probe found.
  The object that stands for a clear-text row is dialed over HTTP/1.1, and an HTTPS row negotiates its version at the TLS handshake.

- A found worker's row states the worker crate's default health checks.

- A found gRPC worker's row asks for its engine's cache events where the policy spec in force at its write reads them.
  The spec is asked for the worker's first model, in the phase of the worker's role.

- Behind a spec applied later, the leader's discovery states that word again for the rows it made.
  A row whose word moved is written once in place, with its id.
  Each replica then starts the worker's stream again: with its cache events, or with its load records alone.

- The apply is answered ahead of those writes.
  Until the pass reaches a row, the row shows its old word.
  A new leader passes when its discovery starts.
  A row that a `RegisterWorker` call registered keeps the word its call stated.

- Each such pass runs once more one check interval later, and then no more.
  A row the first pass left, or did not read, waits that interval.
  One the second leaves waits for the next spec applied or the next start.
  The log line says whether one more follows: `once_more`.

- A data-parallel worker stands as one row a rank, and its rank 0 row holds the engine's one stream.
  The pass turns the rows above rank 0 on before the rank 0 row, and off after it.
  So a stream starts only once every rank's row takes its events.

- Each such write lays the worker's object again, as any write in place does.
  The leader probes the worker at once, and drops its last load report and asks again.
  A spec that moves every found worker's word does so for each of them.

- A found gRPC worker's row states a context window: the widest its model cards state, where each card states one above 0.
  A worker on another wire, or with a card that states none, states none of its own.

- A frame that states an input window or an output window past a row's window is not answered that worker.
  A prefill worker is held to the input alone, and an encoder that takes a pair's media to neither.

- The row keeps its window until a registration whose cards state another.
  A pass that registers the worker again with cards that state none of their own leaves the row's window as it stands.

- A registration that moves the window writes the row in place.
  The worker keeps its id, and with it the work that runs on it, its health and each gateway's veto.
  The first decision behind the registration's answer reads the new window.

- A found worker's row states whether the worker takes images, by its `supports_vision` label.
  A label of `false` states that it takes none.
  Any other value, or no such label, states that it takes them, as a gateway's own selection reads that label.

- A registration whose label moves that word writes the row in place, as one that moves the window does.

- A found worker's row states whether the worker processes media by reference, and whether by the gateway's own pipeline.
  The controller reads both of the worker's runtime, its wire and its `mm_processor` label, as a gateway's own selection reads them.

- A worker under no such label processes none, and neither does one that is not dialed over gRPC.

- A registration whose label moves either word writes the row in place too.

- A found encoder's row and a found prefill's row state the worker's end of the encode handoff.
  The controller reads it of the worker's runtime and its labels, as a gateway's own selection reads them.

- The runtime states the form, and the `supports_ec_transfer`, `ec_role` and `ec_connector` labels state a role on a connector.
  So an encode request over found workers is handed to the encoders that serve its prefill.

- A registration whose labels move the end writes the row in place too.

### What a pass does not register

- A worker that requires mTLS is not registered by a controller that was started with no [client identity](#the-client-identity): every probe of it fails.

- So does every probe of a worker under a private CA that no `--ca-cert-paths` file and no root of the host's trust store holds.

- A worker whose row another maker holds is not the provider's.
  A `RegisterWorker` call's row is one such.

- Where a source lists that worker too, a pass can ask its registration again.
  Such a registration ends ahead of its dial: the worker gets no call of it, and the row stays its maker's.

- A source that lists an address with no scheme meets such a row under either wire.
  A worker that changed its wire is then not registered until that maker's row is removed.

### Roles

- The controller has no routing mode.
  `--pd-disaggregation` selects prefill and decode discovery roles, and `--epd-disaggregation` selects all three.
  Under Kubernetes or Slurm, prefill, decode and encode selectors or job names also select them.

- Under Slurm a job's role comes from the job-name list that names it, and the names must fit the selected roles.

- `--router-selector` and `--model-alias` stay with the gateway.

[What is not built yet](../REFERENCE.md#what-is-not-built-yet) lists what discovery does not do yet.
[Discovery flags](../src/service/controller/workers/discovery/flags.rs)

## A controller of your own

A program built on this crate can be the controller.
Its `main` calls `service::controller::run` with the program's stage catalog, and gets the stock command line.
[Register a Rust stage](extending.md#register-a-rust-stage) covers the catalog.

### Dial workers with a client of your own

The stock controller dials a gRPC worker with the engine clients, by each runtime's own protocol.
A program whose workers speak another protocol hands the controller a connector for its own client.
The connector is the worker crate's `EngineConnector`, the one a host's worker objects take ([Cargo features](embedding.md#cargo-features)).

| Entry | It takes | For a program that |
|---|---|---|
| `service::controller::run_dialing` | The stage catalog and the connector. | Takes the stock command line. |
| `Controller::bind_dialing` | A `Config`, the stage catalog and the connector. | Builds its own `Config` and serves the controller itself. |

`run` and `Controller::bind_with` keep their behavior: a controller started through them dials as before.

The controller asks the connector for each read of a worker whose row states the gRPC wire.

| Read | What the controller calls |
|---|---|
| A registration by the discovery | `dial_grpc` once, then `connect_grpc_with` for a runtime, with the worker key. On the connection: `health_answer`, `model_labels` and `server_labels`. |
| A health probe | `health_answer`, on the connection that `connect_grpc_with` gave the worker's object. |
| A load read | `get_loads` on that connection at each poll, or `subscribe_load_records` where the connection serves the stream. |
| The cache feed | `subscribe_kv_events` on that connection, for a worker whose cache events an index reads. |

A host's own connector that answers `connect_grpc` alone, as the `own_client` example does, sends no worker key: `connect_grpc_with` defaults to it.

- A registration that is told no runtime asks for each runtime the worker crate knows.
  The row states the first one the connector answers for as its engine kind.

- A connection must answer `health_answer`.
  A call that fails is a failed probe, and a registration reaches a worker and tells its runtime by that answer.

- A connection may answer `Unimplemented` to `server_labels`, `get_loads` and the two stream calls where its protocol has none.
  The controller then goes without the labels, the load report or the stream.

- A found worker whose `model_labels` answers `Unimplemented` stands under no model of its own, or under the model its source states by a label.

- A worker that speaks HTTP is dialed with the controller's own HTTP clients.
  The connector is asked for such a worker's load source alone (`http_load_source`).

- The stock command line alone selects a discovery.
  A program that builds its own `Config` runs none, and its workers arrive by registration calls.

- The controller keeps the rest: the discovery's passes, a registration's steps and bounds, the probe schedule, the load monitor's interval, the rows and the leases.

The `own_client` example hands a controller a client of a made-up protocol:

```sh
cargo run -p smg-grand-central --features controller --example own_client
```

[The example](../examples/own_client/main.rs) · [Its client](../examples/own_client/client.rs)

## A gateway that calls the service

A gateway you host can call the standalone service.
Use the generated client or the crate's `service::client::Client` or `service::client::blocking::Client`.
The crate's clients need the `follower` feature.
It builds the protocol and the clients, and no part of the controller.

**The stock gateway.**

- `--grand-central` takes `on` or `off`, and its default is `off`.

- `--grand-central-address` takes one `HOST:PORT` or a comma-separated list for [several replicas](run-as-a-service.md#6-run-more-than-one-controller) and has no default.

- `--grand-central-ca-cert-path` takes a `PATH`, needs `--grand-central-address`, and has no default.

- `--grand-central-address` puts the SMG gateway under the service.
  It needs `--grand-central on`.
  The start refuses the address together with `--worker-urls`, `--encode`, `--prefill`, `--decode`, `--service-discovery` or `--discovery-provider`.
  It also refuses ZMQ worker settings: `ipc://` or `tcp://` URLs, a ZMQ connection mode, `--zmq-engine-count`, `--decode-zmq-engine-count` or `--zmq-startup-timeout-secs`.

- The gateway follows the service's worker list.
  It registers, discovers and probes no worker of its own.

- Its `--model-alias` names a followed worker's model as it names a registered worker's: a request that names an alias finds the worker.

- It opens no cache-event stream and no load stream to a followed worker: that data goes to the service alone.

- When `view.block_size` is unset, it hashes by the model's size as the service told it last, or by 16 tokens where the service told none.
  An explicit `view.block_size` still wins.

- The service tells the sizes in `Welcome.hashing`, and again within a tenth of the grace period of a size it learns, corrects or drops.
  A gateway of an earlier release reads neither, and hashes by `view.block_size` or by 16 tokens.

- When `view.block_size` is set explicitly, the service's leader warns once per model whose block size of record differs, naming both sizes.
  It warns again when either size moves, and not when `view.block_size` is unset or the spec reads no block.

- A model's size of record is the widest that its workers' stored blocks stated.
  It is dropped when the model's last cache-event stream at the service ends.
  Until a first block is stored, it is the widest size that a worker registered with.

- So the warning names a size that some worker of the model stated, not one that every worker stores by.

- The check reads the spec whole.
  Where any profile reads blocks, a model whose own binding reads none is warned too.

- Its `/loads` and `/get_loads` answer 409 `LOADS_CONTROLLER_OWNED`: this gateway polls no worker's load.
  A parent gateway that registered it as a worker counts each load poll of it as failed.

- Its admin routes refuse a worker write with 409 `WORKER_CONTROLLER_OWNED`: add, change and remove workers at the service.

- Its `/readiness` answers 503 until the service's first worker list has arrived.
  It answers 503 too while a pushed spec follows the count of gateways and no count has come: 12 seconds behind a new leader's take while its session holds.

- Its `/policy/explain/{id}` reads the decisions of the gateway's own engine alone.
  A request the service placed has no record there, and the 404 says so.

- The service's `Explain` call reads a decision the service kept, by the request's ID and the gateway's ID: the name the gateway states.
  The gateway's 404 ends with that name.

- Regular HTTP asks for a worker for typed requests, streamed requests, multipart transcriptions and realtime session setup.
  gRPC asks on the first attempt.
  The gateway reports dispatch and completion on the session.

- `--grand-central-answer-wait-ms` sets the wait for each reply in whole milliseconds from 1 to 50.
  The default is 5 ms.
  A service ticket extends the wait if it has more time left.

- The gateway sends the [priority](policy-spec.md#tenants) its request asks for, before the cap.
  The controller cuts that number by its own spec and counts the cut at the request's first decision.
  Where the spec reads a tenant, only its fingerprint crosses for [`match.tenant`](policy-spec.md#the-tenant-and-the-priority-band).

- A spec reads a tenant by `match.tenant`, a canary's `tenants`, a named `tenants` entry's `priority` or `max_priority`, or an active admission's rate limit `by: tenant`, the default.
  The binding's priority match and the admission's queues read the same cut band.

- A spec reads a tenant under a queue that says `order: tenant-fair` too, where its admission is on.

- Its HTTP pair router asks the service for both workers of a pair at once, with the same wait.
  It asks ahead of the route's prefill admission, and the answer is read as the pair arrives there.
  Each side's dispatch and end are reported on the session.

- Its gRPC pair stage asks alike, for a first attempt and for a retry, held to one runtime and transport or to none.

- A pair the service refused, by a shed or a queue, is answered there and takes no place in that queue.
  A pick is placed where a target holds and its prefill has a slot.

- A pair that must wait for a prefill's slot is the gateway's own.
  The service's pick is given up as a failed commit, and the gateway's own engine decides the pair at the queue's head.
  That pair tells the service nothing.

- A pair that arrives while another waits finds the admission's capacity hidden, so no pick holds for it.
  While a queue stands, every pair the service picks for costs it one decision and one release.

- Under `plans.pd-pair.decode: after-prefill` the pair states its later decode, and the service issues the prefill's lease alone.
  Behind the prefill's answer the HTTP pair router asks the service for that decode again, with the same wait, and sends the decode the answer names.

- That router asks once.
  Where the call takes no decode, it sends the decode the first answer named.
  A call that reaches the service ahead of the prefill's dispatch report is refused so, and the service books that decode at its send.

- The gRPC pair route asks for that decode again too, behind the prefill's answer and with the same wait.
  Its call states no runtime and no transport.
  The route holds each decode the answer names to the request it built, and sends the first decode where none holds.

- A pair is asked under the request's own id, the body's `rid`, and so is a decode asked again.
  The gateway's own engine is stated the same id where it decides either.
  So a spec that reads `rid: true` keys a pair as it keys a single request.

- A pair's ask states the caller as a single request's does, in the same two fields.
  Under a spec that matches on the request the service finds a pair's binding by them, as it finds a single request's.

- Its gRPC encode stage asks the service for an encode request that carries an item: its pair and each item's encoder in one ask, with the same wait.
  It asks ahead of the stage's prefill admission, as the pair router does.

- An encode request with no item is its pair alone.
  The stage asks the service for it as the gRPC pair route asks for a pair, and the answer names no encoder.
  A pair the stage's own rules refuse is passed over.

- An encode request with no item that names its worker is asked as its pair too.

- Such a pair states its later decode as a gRPC pair does, and the stage asks for that decode again behind the prefill's answer.

- An encode request's ask states the caller as a pair's does, by the same call.
  Under a spec that matches on the request the service finds an encode request's binding by it, as it finds a pair's.

- A shed or a queue of the service is that request's answer.
  Where the gateway's own engine decides the request and places nobody, the stage may ask that engine once more.
  The service is asked once for a request's first decision.

- Under `plans.pd-pair.decode: after-prefill` an encode request states its later decode, as its pair does.
  It states none where its decode is held to the workers that take images, or where its encoders split its demand.

- Behind the prefill's answer the stage asks the service for that decode again, by the gRPC pair route's call.
  The call names the prefill's lease, and states no item and the body's `rid`.
  The first answer's encoders stand.
  A decode the gateway's own engine placed asks the service nothing.

- An encode request that names a LoRA adapter, or asks for selected-token scores, is held to the one runtime that serves it, and is asked under that hold.
  One with an item that names its worker is asked too.
  A retry selects its pair alone and is asked too.

- With no session, no answer in time or no target it can send to, the gateway's own engine decides over the followed list, under the policy spec the service pushes.
  Until the first push it runs the spec its own flags mean.

- A request that holds its controller's ticket is not decided so with no answer: it keeps the ticket and asks again.
  Nor is a first ask of a band that the gateway's own spec holds: it waits on the gateway's own ticket, and asks again where no ask is out.

- A request the gateway decides so under a session that stands tells the service its end, and no dispatch ([what each call does](#what-each-call-does)).
  With no session it tells nothing.

- A pair may go unanswered for a cause that the link states, as no session or no answer in time.
  Where the gateway sheds such a pair for want of a worker and one came free on each side, it may ask its own engine once more.

- The pair that this second ask places tells the service nothing of its end.
  A pick that the gateway gave up is asked once: the service charged that request.

- A pair that the placing call does not ask of the service by its own rule is asked once.

- It says the veto of its own circuit breaker.
  Where an answer names a worker that breaker refuses, the gateway passes the target over.
  It tells the service where another worker stands.
  It says no veto of the liveness kind.

- The service then answers that gateway the worker no more while the veto stands, and answers every other gateway as before.
  The veto ends with the breaker's open window, or sooner by the gateway's lift.

- The gateway lifts the veto where a status the service tells puts its breaker on trial.
  Behind each event of the worker it lays, it takes the veto back once that breaker lets a request through.

- The window is the gateway's `--cb-timeout-duration-secs`: 60 seconds where none is stated.
  With `--disable-circuit-breaker` no breaker opens, so the gateway says no veto.

- Another worker stands where the service can still answer it to this gateway.
  It is ready by its status, the gateway dials it, it states every wire the refused worker states, and it bears no veto of this gateway.

- The request's own list is read.
  For a worker of several models, so are each model's workers of its role.

- A worker the veto would leave alone says nothing: the service answers it on, and the gateway passes it over as before.

- While a veto stands, the list's other workers can go out: by a leave, by their status, or behind the service's own breaker.
  The service then sheds that gateway's requests of the list until the veto ends or is lifted.

- A breaker that lets a request through with nothing told of its worker keeps its veto.
  Until its end the service sheds a request that the refused worker alone can take: one whose binding holds it to labels that worker alone carries.
  The gateway's own engine would place it.

- The pair of the pair router's deep health probe is not asked: the gateway's own engine decides it.

- The pair router's token count is not asked.
  It is a single request over the prefill workers.
  A `Decide` frame names no worker list, and the service would read the model's `single` workers for it.
  The gateway's own engine places it, and the service holds no lease of it.

- A load limit of that engine that reads a load report holds the count on no ticket.
  No load report reaches that gateway.

- On the gRPC routes a request held to one runtime and transport is asked: every retry, and a first attempt that names an adapter or asks for token scoring.
  The service numbers each row by its runtime over its transport and tells the number beside the row (`WorkerRow.wire_number`).

- The gateway's client asks under the number the service reads the held workers' rows by: the told number, or a registered one.
  The gateway's own engine decides where those rows bear no one number, where another listed worker bears the same registered number, or where no listed worker is held.

- A pair or an encode request so held is asked too, and so is the retry of either.
  Its frame demands the one number the service reads the held workers by in every list it reads.
  The gateway's own engine decides where two lists are read by two numbers.

- A decode asked again, a pair's or an encode request's, states no hold.
  The gateway holds the answer to the pair's runtime itself.

- A routing key keeps the worker the gateway's own hash ring gives it.
  Under `consistent_hashing` the gateway's frame states where the key stands on that ring, and the service walks its own lay of the ring from there.

- That holds a single request, a pair's two sides and a decode asked again.
  An encode item whose key carries its text is placed by that text on the same ring.

- A prompt under `prefix_hash` keeps the worker the gateway's own hash ring gives it.
  The gateway's frame states where the prompt's heads stand on that ring, the deepest head's first and 64 at the most.
  The service walks its own lay of the ring from the first of them.

- That holds a pair whose two sides read the ring by the one word too, and a decode asked again.

- A prompt whose request names its profile keeps that worker too: its frame states the places that the named profile reads.

- One shape is still placed by the service's own ring: a prompt named to a `prefix_hash` profile under a binding whose own profile is the plain ring.
  Its frame states its routing key's own place alone, which a profile of the plain ring reads.

- A spec may name two ring rules for one model beside a match on the request.
  Each frame then goes by the profile that decides its request.
  A key ring's frame states its key's place, and a prefix ring's frame states its heads' places at that profile's depth.

- A `single` binding's canary may read a hash ring by a place of its own.
  Its frame carries those places in `DecideRequest.canary_ring_positions`, and an older gateway that omits them falls back to the canary stage's own ring.

- A realtime session's set-up is asked as a `single` request of its model, with the same wait.
  Its lease is dispatched at the set-up and ends with the session, with no outcome.
  A shed or a queue is the set-up's answer.

- The ask states the set-up's one hard demand: a worker that takes a realtime session (`Demands::realtime`).
  The service picks among the `single` workers of the model that advertise the `realtime` label.
  It sheds a model that has none under `realtime`.

- A service built before the demand reads none of it, and picks among every `single` worker of the model.
  So the gateway still takes the first of the answer's targets that advertises the label: the pick or an alternate.

- With none, the answer is given up and the gateway's own engine decides.
  That costs such a service one decision and one release.
  The gateway's own engine is handed no demand: its route's rule holds a set-up it decides.

- A session whose gateway the service let go, or whose leader changed, runs on uncounted until the gateway's next `Hello`.
  That hello's pages list the session's lease as dispatched on its worker, and a service that offers protocol 3 holds it again.

- A pushed spec goes in force under the next generation number of the gateway's own engine.
  A push the gateway refuses is answered in the refusal's words, and the spec in force stays.

- A spec the gateway runs already is answered taken and is not applied again, so a session dialed again costs no generation.

- One spec the gateway runs already is applied once more: the one it started under, where a `share` of `auto` stood as one host alone.
  Its first push puts it in force under the controller's count of gateways.

- A pushed spec can be an [audit's](guarantees.md#an-audit): the standing spec with the audit's compare profiles, under profile names that begin with `audit/`.
  The gateway checks it as it checks every pushed spec.

- One reader takes the pushes.
  If it ends, the gateway logs one error and runs the spec in force until it starts again.

- At its shutdown the gateway leaves the service behind its drain.
  It ends its reader and its link and waits for both, so the service reads the session's end then.

- A pushed spec also rules how the gateway pairs and whether its routes shed: its `plans.pd-pair.pairing` and its bindings' `shed_when_all_vetoed`.
  Where the bindings differ on the shed word, the routes steer.

- A pushed `view.block_size` moves the page of the trees the gateway lends its engine.
  A push of another size lets go of every such tree, token and string, and each model starts from an empty tree.
  A spec of the size in force moves nothing.

- Behind a refused push the gateway's own engine keeps the spec it ran, and the service decides under the new one, until it pushes a spec the gateway takes.
  The service logs the refusal, and its spec read call lists it.

- The gateway accepts `labels` on a binding in a pushed spec.

- Under such a spec the service holds a request the gateway asks it for to the labels.
  The gateway's own engine holds one it decides itself.

- A push that changes a model's `index` entry lets go of that model's trees of the old size or cadence.
  The model starts from an empty tree.
  Another model that keeps the old numbers keeps its trees.

- A pushed spec can set `explain.sample`, and clear it.
  The gateway restates a request's id while the spec in force keeps a sample, so a kept decision stands under the id the response shows.

- The gateway restates the id while the spec in force issues session ids too.
  While the spec does neither, a client's own `x-smg-request-id` stays as it came.

- Its dial is plain by default.
  Start the service without `--tls-cert` for it, and name the gateway listener in `--identity-as-told`.

- With `--grand-central-ca-cert-path` its dial is TLS and never plain.
  The flag names the PEM file of the root that proves the service's certificate.
  The gateway trusts that root alone and holds the certificate to the address's host.

- For server-only TLS, start the service with `--tls-cert` and `--tls-key`, and list the gateway listener in `--identity-as-told`.
  For mutual TLS, add `--gateway-client-ca` on the controller and `--grand-central-client-cert-path` and `--grand-central-client-key-path` on the gateway, omitting `gateway` from `--identity-as-told`.

- The gateway's start reads the root file as its dial does.
  A file it cannot read, one with a block that does not decode, or one that holds no certificate refuses the start.
  A certificate that does not parse is passed over beside one that does.

- A gRPC worker of the list gets each advertised model's tokenizer from its `tokenizer_path` or `model_path` label, else `--tokenizer-path` or `--model-path`, else its `model_id` label or that model's ID.
  If loading that source fails, the gateway fetches the worker's bundle via `GetTokenizer`.

- An HTTP worker of the list is dialed with the gateway's own client settings, as a worker it registers is: `--request-timeout-secs`, `--upstream-pool-idle-timeout-secs` and `--ca-cert-paths`.
  A request such a worker does not answer inside the request timeout ends in 504.

- A worker of the list takes the gateway's own breaker settings, as a worker it registers does: `--cb-failure-threshold`, `--cb-success-threshold`, `--cb-timeout-duration-secs`, `--cb-window-duration-secs` and `--disable-circuit-breaker`.
  With none stated, 10 failures in a row open its breaker for 60 seconds.

- The service keeps a breaker of its own for each worker, by [its own numbers](#what-each-call-does).
  No option of a gateway reaches that one, so two breakers judge one worker.

- The gateway presents no client certificate to a worker of the list and calls it with no key.
  `--client-cert-path` and `--client-key-path` reach no such worker, and `--api-key` is no such worker's key.

- Under `--upstream-http2`, a worker of the list on a clear-text URL is dialed over HTTP/2 where its row states that it answered HTTP/2.
  The gateway probes none.
  A control call's row states no HTTP/2 and is dialed over HTTP/1.1.

- Without mutual TLS, it states `<HOSTNAME>-<port>` (or a random name with no `HOSTNAME` or port 0); under mutual TLS, it states its certificate subject.
  Its start logs `Grand Central: gateway <name> follows the workers of the controller at <address>`, ending `, under TLS` or `, under mutual TLS`.

- Two gateways that state one name end each other's session in turn: `ABORTED`, "a newer session of this gateway took this one's place".
  Each gateway's retry warning then says that another gateway states its name, with the name as `gateway_id`.

**The reference client.**

- It dials and asks `Leader`, opens a session and sends one decision at a time.

- It reads the session's frames at each report: a pushed spec leaves the stream's window then.
  Its `Hello` says no `reads_counts`, so a controller sends it no count frame and no `HashingPush`.
  A client that reports nothing reads none.
  A gateway that stays holds a `Link`, which reads every frame.

- A session opened on a standby is answered `NotLeader`, with the leader's address where the standby knows it.

- It reports `dispatched`, `completed` and `released` when its caller asks.

- Use `connect_with` for a configured TLS endpoint.

- The client exposes `welcome`, `term_floor`, `gateway_id`, `hashes_cut`, `session_end` and `watch_workers`.

- `Watcher` can apply worker events and resume positions to a local store.

**Concurrent requests.**

- Clone a `service::client::Link`: it shares one session and one decide stream.

- An ask takes one credit and waits for its own answer inside its budget.
  With no credit left an ask does not wait for one: it is refused at once.

- A non-mirror ask (`DecideRequest.mirror` unset) the link sends again says so (`DecideRequest.again`), once, where a session's end left its id with no answer read.
  The controller then ends what the unread answer issued, unless it answers the ask busy before it decides it.

- `Link::veto` says the host's veto of a kind on a worker for a length, about 71 minutes at most.
  A length of zero lifts it.
  Every hello of the link lists the vetoes that stand, so a controller holds them after each dial.

- `Link::say_breaker_vetoes` leaves the breaker's kind to the crate.
  The asked call's second half then says the host's veto where it passes a target over for the host's own circuit breaker.

- It says one frame a window, for what is left of the breaker's open window, and only where another worker stands.

- That veto is counted and said under one session, by the gateway its welcome names, and ends with it.
  On such a link the next hello lists no veto of the breaker's kind, and a window still open says its veto again.

- Reports go through a bounded queue, and a full queue ends the link.

**What stays with the host.**
The host handles dispatch, fallbacks, retries and lease ownership.
It handles reconnection too, unless it starts a [`LinkKeeper`](#a-keeper-of-the-link).

[Reference client](../src/service/client.rs) · [Worker watcher](../src/service/watcher.rs)

### The calls

| Scope | Call | What this build serves |
|---|---|---|
| Any gRPC listener | `Leader` | The known leader, its address and its term. |
| Gateway | `Session` | A gateway's session: its hello, then its dispatch, completion, release and veto frames. |
| Gateway | `Decide` | A bidirectional stream of decisions for a present gateway. |
| Gateway | `WatchWorkers` | A snapshot, or a resume from a position, then membership and status changes. For all models or a named set. The leader serves it, and so does a synced standby. |
| Control | `RegisterWorker` | `ADD` (default), `REPLACE`, or `UPSERT` by URL. |
| Control | `PatchWorker`, `DeregisterWorker` | Guard by worker ID and revision. |
| Gateway, Control | `FlushWorkerCache` | Purges controller sent-prefix trees and predictor records for named workers or every registered worker, optionally scoped to one model. |
| Control | `GetSnapshot` | The leader's redacted `SLICE_WORKERS`, `SLICE_HEALTH`, `SLICE_LOADS`, `SLICE_SESSIONS`, `SLICE_LEASES`, `SLICE_SPEC`, `SLICE_PLUGINS`, `SLICE_KV_INDEX` and `SLICE_GATEWAYS`. A synced standby answers `SLICE_WORKERS`, `SLICE_SPEC`, `SLICE_PLUGINS` and `SLICE_KV_INDEX`. |
| Control | `Explain` | Read a sampled decision by gateway and request ID on the leader. |
| Control | `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec` | [Read and preview a spec](run-as-a-service.md#5-change-the-spec) with `smg spec` under the [update rules](guarantees.md#updating-a-spec). Enforce, audit and rollback return `UNIMPLEMENTED`. |
| Control | `StepDown` | The leader hands its lease over, after a bounded wait for a synced standby, or for the one a caller names. |
| Control | `WatchRegime` | The leader's overload word and counts for each model and zone, at an interval. |
| Replication | `Replicate` | A standby follows the leader's term. It replays retained events or restores a snapshot. |

### What each call does

**`Leader`.**
One lease covers all models.
The call takes no principal.

**`Session`.**

- Start with `Hello` naming the caller and a protocol range containing 3 or 4.

- `Welcome` returns identity, limits, the spec generation in force (0 where the controller runs none) and each model's block size of record in `hashing`.
  It leaves `needs` unset.

- A size of record that moves behind the `Welcome` is told again in a `HashingPush` (`ControllerFrame.hashing`), the list whole, within a tenth of the grace period.
  It goes to a session whose `Hello` sets `reads_counts`, and a reader that knows no such frame reads past it.

- A new session replaces the earlier one for that gateway.
  Hello can restore vetoes.

- The controller pushes its policy spec behind every `Welcome` where it holds one, and again at each generation that enters.
  A session welcomed ahead of the spec's bytes is pushed them when they arrive.
  It waits for no `SpecAck`.

- A `SpecAck` ends nothing.
  The session keeps the last one, and `GetPolicySpec` lists it for each gateway whose session stands.

- Each frame states how many gateways are present at the leader, the reader's own among them (`ControllerFrame.gateways`).
  A gateway counts from its `Welcome` until its grace period ends with no new `Hello`.
  A gateway's own engine reads the count where its spec states `share: auto`.

- A count that moved is told within a tenth of the grace period.
  Where no other frame is due, a frame with no member tells it.
  Such a frame is never a session's first, and a reader of any build takes it: it reads the frame's term and no member.

- That frame goes only to a session whose `Hello` says `reads_counts`: its gateway reads its counts.
  A `Link` says so always, and is told each moved count with or without a pushed spec.
  A client that reads no frame says no such word: no count frame fills its window.

- A count of 0 states none, and the count stated before stands.
  A standby's `NotLeader` states 0, and so does a leader for one grace period behind its take.
  Its list fills one `Hello` at a time, and an early count would hand each early gateway the whole.

- The field has presence: a controller that states its count writes it on every frame, a 0 too.
  A gateway that holds no count awaits one while such a session stands.

- A `Welcome` without the field is of a build before it, whose controller states none ever.
  Its gateway is one host alone from that `Welcome`, whatever count it held: it takes the whole, and its log says so in one line.
  A later frame's count takes its place.

- A gateway that holds no count and had no session for one grace period is one host alone too, by its last `Welcome.grace_period_ms`.
  So a controller that left ahead of its first count keeps no request out for good.

- Each leader frame also states `ControllerFrame.serving_window`, the healthy single-model serving servers' running-window sum, or `0` when auto-bounding does not apply.
  A moved window wakes `reads_counts` sessions at the same sweep cadence as `gateways`.

- `NotLeader` omits `serving_window` so the prior bound stands while reconnecting, and a new leader refreshes its window ahead of its first `Welcome`.
  Servers reporting `max_running_requests` only in load scrapes state `0` on a new leader until the first scrape lands.

- A `Welcome` without `serving_window` is of an older build, and its gateway keeps its fallback bound.

- A `Hello` on protocol 3 that counts a lease or a pin is followed by its `HelloPage` frames, ahead of the `Welcome`.
  The controller restores the single leases and the pairs' sides they list, and `Welcome.leases_restored` counts them.

- It restores the session pins they list behind the leases, and `Welcome.pins_restored` counts them.
  [When a gateway meets a new leader](guarantees.md#when-a-gateway-meets-a-new-leader) has the rules.

- A gateway that follows a controller through this crate lists its leases on those pages, to a replica whose `Leader` answer offers protocol 3.
  A pair's lease is listed as its two sides, and a decode that no call issued as chosen.

- It lists its sessions' pins behind them: where each keyed request, or keyed side of a pair, was last sent.

- No page says where an encode request's items went: its lease is listed as its pair's two sides.

**`Decide`.**

- It accepts single decisions, a pair at its prefill, and a decode call that names the pair's lease.

- It accepts an encode request that carries its items (`DecideRequest.encode`).

- It accepts a prefill or a decode request that its plan pairs no side of.

- A frame's model is read as the worker registry reads a request's.
  The wildcard `unknown` names every model's workers: a host states it for a request that names no model.
  A frame whose name nobody serves is shed `NoEndpoints`.

- For a request that names no model, typed or streamed through unread, an SMG gateway's regular HTTP router states the one model its workers name.
  Where they name none, or more than one, it states the wildcard.

- A `single` binding's canary decides its requests there too, by the key, the seed, the tenant and the headers the frame carries: see [a canary profile](policy-spec.md#a-canary-profile).

- A `pd-pair` or an `epd` binding's canary decides a pair there too, at the pair's first frame: under `epd`, the encode request's.
  The lease keeps whether the canary took the pair, and the decode call that names the lease follows it, whatever that call's frame states.

- An `epd` canary's profile for the encode side (`canary.profile.encode`) places each item of a request the canary takes there too.
  One frame's answer names the pair and each item's encoder, and the canary takes both or neither.

- A decode call its lease refuses gives `Busy` under a reason of its own.

- Under `plans.pd-pair.decode: after-prefill` the pair's lease keeps the revision of its prefill worker's row, as the first decision read it.
  A decode call that finds the row at another revision is shed `NoEndpoints` under `prefill-gone`, and no stage is asked.
  A status change moves no revision.

- A lease restored from a gateway's page keeps no such revision.
  Its decode call is shed the same way, and the pair keeps its first decode.

- An encode request's answer names its encoders beside its pick (`DecideAnswer.encode`): one per item, or one for all its items where it sets `one`.
  No lease is issued for an encoder.

- A custom `refusal` block on a rate limit, scheduler or `has-capacity` filter crosses on `Decision.refusal` beside a `Shed` or `Queue`.
  Picks and default refusals omit the field.

- The gateway checks the block's status (400 to 599) and header bounds.
  A malformed block, or one on a pick, is dropped with a warning while keeping the decision.
  Missing or dropped blocks use default status and headers, and gateway-reserved headers are stripped.

- A `Dispatched` on `Session` that names the encode side of a pair's lease says that the request's encode is out.
  While the pair's prefill waits, the controller keeps the lease past its dispatch deadline.
  The hold ends at the prefill's `Dispatched`, at a `Released`, or with the gateway.

- A request can be answered `Busy` with an unspecified reason, and its gateway then decides it, or holds it and asks again.
  Among the cases: a frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan.

- A controller that holds no spec answers every request so.
  It sheds nothing: a shed is a spec's own word.

- A leader that holds a watch for its unproven worker list answers every request so too, until that list is proven.
  Its gateways decide over the lists they kept.
  The `WatchWorkers` list below says when.

- A binding can [match by tenant and priority](policy-spec.md#the-tenant-and-the-priority-band).
  It reads the frame's `RequestFacts.tenant` and the number from `RequestFacts.priority` after the cap.
  The service checks no caller: a frame's tenant is what its client's own check resolved.

- A frame with no tenant matches no binding by tenant.
  It goes to the next binding that takes it.
  The controller applies its cap even when the number in the frame is 0.

- The controller pushes such a spec too.
  A host without `stating_tenants` refuses a push with `match.tenant` by the field's path and keeps its current spec.
  Every catalog takes `match.priority`.

- No frame states a request's estimated uncached tokens.
  The controller estimates them when deciding a single, pair or encode frame.
  It subtracts the deepest cached prefix in its cache-event index (for pairs and `epd`, over the prefill list).

- So the controller takes [`match.uncached_tokens`](policy-spec.md#the-estimated-uncached-tokens) on `single`, `pd-pair` and `epd` bindings, beside `override: allowed` too.
  The same section says what it refuses there, and what a gateway that decides by itself estimates.

- The controller pushes such a spec too.
  A host whose catalog does not say `asking_by_placing_calls` refuses the push by the field's path, and its own engine keeps the spec it ran before.

- A request's session key is the one its frame states (`RequestFacts.session_key`).
  The controller derives none.
  Under a spec that matches on a fact of the request, a [sessions rule](policy-spec.md#sessions) pins a request by that key, under the binding that takes the request.

- So a client owes one thing: the key it states is read by `view.routing_key`, or by the sessions rule of the binding that takes the request.
  `InProcess::place_asked` does that.

- A client that reads the sources by the model states the key a model's bindings read alike.
  Where they read two keys it states none for a model whose first binding matches on such a fact.
  The controller pins no request of that model, and says no word of it.

- The controller pushes such a spec too.
  Every host takes its `view.routing_key`, whatever its catalog says.

- A host whose catalog does not say `keying_by_binding` takes a push of one key.
  It refuses a push of two keys, which `sessions` rules alone name, by the later binding's `sessions`, with a warning, and its engine keeps the spec it ran before.

- That host still asks the controller.
  Its frames state the key its kept spec reads, or none where that spec names no key source.
  The controller pins a frame by the key it states, under its own spec's rule, and pins none that states no key.

- The profile a request names is the one its frame states (`DecideRequest.named_profile`), over a session of protocol 3.
  Under a binding that says [`override: allowed`](policy-spec.md#a-request-that-names-its-profile), that profile decides the frame.

- A locked binding ignores the name.
  A name the binding cannot take is shed as declined, under `profile-override`.
  A frame's name is 256 bytes at most.

- The controller declines a name under which one model's requests would read who holds a prompt by rows of two kinds.
  Its catalog does not say the sum of the placing calls, which a gateway's own engine does.

- A client of an older protocol states no name, and its requests go to their bindings' own profiles.

- The controller pushes such a spec too.
  A host whose catalog does not say `naming_profiles` refuses the push by `bindings[N].override`, and its own engine keeps the spec it ran before.

- A session id is the client's to issue, under a rule that says [`issue_session_id`](policy-spec.md#a-session-id-the-engine-issues).
  The controller issues none: a frame states the issued id as its request's key, and the controller pins it as any key.

- So a client owes two things.
  It lends a request an `engine::IssuedSession` where it asks, and `InProcess::place_asked` then states the id.
  And it hands the id to its own client: its owned answer takes it from that value (`Placed::issuing`).

- A client that states no id has its keyless requests placed by the profile, and no response of its bears the header.

- The controller pushes such a spec too.
  A host whose catalog does not say `issuing_session_ids` refuses the push by `sessions.<name>.issue_session_id`, and its own engine keeps the spec it ran before.

- The controller's one session table takes the ids of all its clients.
  A client that never sends its id back leaves one pin a request, and a full table records no new key.

- A single-phase frame can set `DecideRequest.mirror` on protocol 4 to ask for a worker of a binding's `shadow`.
  Both `Link` and `Client` refuse `mirror` unsent below protocol 4 so an older controller never places a copy on the live side.

- Pairing `mirror` with another phase, `decode_later`, `decode_of`, `encode`, `named_profile` or `ticket` is out of range, and `again` on a mirror ask ends no earlier lease.

- The controller accepts a `shadow` with `labels`, including profiles that run a stage keeping worker load reports.
  It places valid `mirror` asks from an isolated copies engine without moving non-mirror counters.

- `Link` omits mirror pins from `Hello` pages and lists held mirror leases as `chosen` singles with no session key, including while an unread end awaits replay.
  The controller reconciles or restores them as copy leases without affecting live leases or live pins.

- The controller pushes such a spec too: a gateway under a controller sends no copy yet, so it refuses the push at `bindings[N].shadow` and keeps its earlier spec.

- `Link` adds `again` to no mirror ask: a session's end keeps no mirror ask's id, and a non-mirror ask sent again under the same id still says it.

**A request's end.**
A `Completed` frame on `Session` ends the side of the lease it names.
The controller also records it on the served worker's circuit breaker, under a lease on file and under a gateway's own id.

- The worker the frame says served must be the one the lease books on that side.
  A frame that names another records nothing.

- The side must be live when the frame arrives.
  A second completion of a side records nothing, and neither does one behind its release.

- Ten failures in a row open the breaker for 60 seconds.
  Each must come within 120 seconds of the one before, and any gateway's success starts the count again.

- After the 60 seconds every request passes.
  Three successes in a row close the breaker, and one failure opens it again.

- A failure is a status the worker's rule retries: 408, 500, 502, 503 or 504 by default.
  A 429 records nothing.

- A frame with no HTTP status is read by its class: a server's error and a timeout are failures.

- A failed connect and a cancel record nothing, whatever status the frame states.
  Neither does a release.

- A request the gateway decided itself ends under the gateway's own id, which names no lease.
  Its completion is recorded by the same rules of status and class.

- Two things stand in the lease's place there: the controller holds an object for the worker the frame says served, and that worker's role is the frame's side.
  A frame that fails either records nothing and is not refused.
  The encode side records nothing, as under a lease.

- One session's failed ends under own ids are recorded one short of what opens the worker's breaker: nine in a row under the default of ten.
  Its next is recorded nowhere, until its own good end for that worker starts the count again.

- So one session's own ends alone open no breaker.
  One failure at least of the row that opens it comes under a lease or from another gateway's session.
  A gateway whose session starts again counts from nothing.
  A frame sent twice is counted twice, inside the bound.

- The count is of what the session recorded.
  A good end under a lease does not start it again, and it keeps no 120-second window.
  Both err to recording less.

- An end under an own id moves no breaker that is not closed.
  At an open breaker and at one on trial it records nothing, failed or good.
  A breaker on trial then waits for an end under a lease, and every request passes meanwhile.

- The controller writes one warning the first time a session's failed end meets the bound, with the gateway and the worker.

- A good end under an own id starts a closed breaker's count again, and nothing bounds how many one gateway says.

- The two kinds of end keep no order between them.
  A good end under a lease can be counted behind a failed end the gateway sent later under its own id.

- A dispatch and a release under a gateway's own id are read whole and count nothing.
  No frame under such an id waits behind the leases' frames.

- The crate's call tells such an end ([Placing a request under a controller](#placing-a-request-under-a-controller)).
  The SMG gateway's regular HTTP router places a single request by that call, so it tells the end of one its own engine decided behind an ask.

- An open breaker holds a worker back only under a filter that reads it, such as `healthy`.

- A standby that has not led before takes the lead with its breakers closed.
  A worker the old leader held back is tried again, and ten failed ends in a row hold it back again.
  A standby that led before keeps its own breakers.

- A leader doubts a worker by the worker crate's liveness check, on the worker's own object, and every decision reads it.
  A replica runs that check while it leads, so a new leader doubts a worker again once its own check sees it.

- The breaker's own series do not show on `/metrics`: the controller installs no recorder for them.

**`WatchWorkers`.**

- Resume from a term and sequence.
  A position outside the retained history can require a new snapshot.

- Each event on the stream also states the take that wrote it, where the replica knows it, and a watcher hands it back on a resume.
  After a lost lease record two leaders can take one term and write different rows at the same positions.

- A replica that knows another take for the term answers as for a position under another term.
  Where the replica knows none, or the watcher states none, the term and the sequence alone decide.
  An older build on either side is such a case.

- On a held resume with no pending event to send, the response carries `x-smg-watch-caught-up`.
  A watcher may then treat its held rows as current.
  Older controllers never send it, so quiet reconnects keep copied vetoes lowered until an event or snapshot lands.

- The service refuses `with_needs`.

- A replica whose first take finds no row leads an unproven worker list.
  An unsynced standby does too, even over rows it already holds.
  Its registrations are still to come, and a row may wait for its probes.

- That leader holds a watch that resumes from a position of another run, one its log never held.
  The stream stays open and silent.
  Its watcher keeps the list it holds.

- A position under a term reused by a restore from another take, an unverified restore or a rollback counts as another run's too.

- A watch that resumes from a position that leader's own log passed and no longer holds follows this run.
  It gets `SnapshotRequired` at once, as ever, and turns nothing: the leader goes on deciding.

- A position of a run before whose number falls among those this run's log passed reads as this run's and gets `SnapshotRequired` at once.
  Its odds are that count of positions in 2^48.
  Where the lease lives in the process two runs share a term, which rules nothing out.

- The list is proven once a row stands, no row is pending, and no row and no status has been written for 5 seconds.
  It also counts as proven 120 seconds after the replica's lead first opens, whatever its rows read.
  No flag sets either time.

- The held watch then gets `SnapshotRequired`, and its watcher asks for the new list.

- The leader looks at its list from its first take of the lead, with or without a watcher.
  A list that was proven before a gateway returns holds no watch: that gateway's watch gets `SnapshotRequired` at once.

- From the first watch it holds so, the leader answers each `Decide` request `Busy` with an unspecified reason, until the list is proven.
  A request that arrives ahead of that watch is decided as ever, or answered `Busy` too where the list holds no worker for it.

- A watch that asks for a snapshot is never held: it gets the list as it stands, proven or not.

- A synced standby that takes the lead over a row leads a proven list and holds no watch.
  It tells a row that still waits for its probes as pending.

- A leader that gives its lead up and takes it again keeps what its first take found.
  A gateway's term floor above the leader's term makes a leader do so.
  An unproven list stays unproven for the rest of its 120 seconds, and its held watches are held again.

- The leader does not know which registrations are still to come.
  A worker registered behind the proof arrives as an event, and so does one registered behind the 120 seconds.

- A row whose second probe is due past the 120 seconds is told as pending.
  A list whose rows or statuses are written more often than every 5 seconds is held to the 120 seconds.

- A standby serves the watch while its `Leader` answer says `synced`.
  It tells the leader's rows and events at the leader's positions and terms, as it applies them.

- A standby that is not synced answers `UNAVAILABLE` and names the leader it knows.

- A watch that resumes from a position its standby has not applied yet is held until the standby applies it.

- A watch held so ends with `SnapshotRequired` when its standby takes the lead: a leader holds no position past its own head.
  A standby that takes the lead over no row holds the watch on, as the leader of an unproven list.

- A watch gets `SnapshotRequired` at once where its standby knows another take for the term, or its log cannot reach the position.
  It is the same under a term reused by a restore from another take, an unverified restore or a rollback.

- A watch that finds its standby out of sync ends with `UNAVAILABLE` and the known leader.
  The watcher can resume from its position at any synced replica.

- A watch open across any restore gets `SnapshotRequired` at its next read of the log, even at a place the new history holds.
  If the standby has already restored and caught up, a watch whose position the log lost also gets `SnapshotRequired`.

- A change of leader ends a watch on a standby, and that standby's own take can end it too.
  A watch that finds its replica leading first stands under the new term, and ends with `ABORTED` as a leader's does.
  Every watch ends with `ABORTED` when its replica stops.

**The worker calls.**

- An upsert that changes role, wire or models makes a new incarnation.
  Any other change is made in place.

- `RegisterWorker`'s `wait_ready` requires probes disabled.

- A patch sets and removes labels and can replace overload thresholds.

- A deregistration with `drain` marks the row draining, or removes it at once when `drain_settle_secs` is zero.
  With counted leases it leaves when the last ends or the drain window (`drain_settle_secs`, default 5 s) elapses; otherwise it waits the window.

- A leader re-arms control-owned draining rows under its new term after a leadership change.
  Re-registering the URL cancels pending removal, and a call without `drain` removes the row immediately.

- A patch or a deregistration of a row that another maker holds is refused with `PERMISSION_DENIED`, whatever revision it names.
  A row that discovery wrote is one such.

- A decision made behind an acknowledged registration, drain or removal reads the fleet that call left.

**`GetSnapshot`.**
Name the slices, or name none for all nine.
A request that names none is told the session keys it states, and no session row where it states none.
A controller with no spec source refuses such a request for its spec slice, and a standby for its leader's own slices.
The spec slice includes retained generations with a store.

- The health and the loads slices tell of the workers the worker rows name, under the same limit.

- One page's bytes bound a worker's row, its health and its sample together, so every slice asked ends at the same worker.

- A health row is what a decision reads of the worker at the call, with the count of gateways whose veto stands on it.
  An SMG gateway's breaker veto counts there until its window ends or the gateway lifts it.

- Its `probe_failures` counts the worker's failed probes in a row.
  A passed probe sets the count to 0, and so does a health verdict.
  A replica that never probed the worker reads 0.

- The verdict on a ready worker and on a not ready one stands on that count.
  A pending worker's verdict counts all of its probes, not this run.
  A failed worker's count grows until a probe passes.

- Its `since_ms` is how long the worker's status has stood at this replica, at least.
  It reads 0 while the status moves, and the field's largest value for a longer time.

- That time is the status's age alone: a stall, an open breaker and an overload verdict carry none.
  A new leader counts from its own lay of the old leader's word, so its time trails that write.
  A replica restored from a snapshot counts from the restore.

- A load sample is the worker's last report, its ranks summed, aged at the call.
  A worker with no report has no sample.

- The leases slice tells each side in flight, issued or dispatched: one row for a single's lease, two rows of one id for a pair's.

- The lease rows come the longest on file first, and a cut keeps those: `limit` rows, and 3,000 rows or 1 MiB whatever is asked.
  With models named, they are the sides on the workers that serve one.

- A lease row names its gateway by its subject, or by `fingerprint` and sixteen hex digits where the gateway holds no session.
  It names its request by the fingerprint of its id.

- Reading the leases makes each deciding thread wait one pass over its own file of leases: under a millisecond as measured.
  Ask the slice as an operator does, and never on a timer.

- The pass reads a file as far as 4,096 sides, a pair counted as two.
  A longer file is read that far, and `truncated` is set.

- Each call reads a longer file from the table's start, in the table's order, which is no order of age.
  The rows are then the longest of the part read: a side in the rest is not told, however long it waits.

- The gateways slice tells each gateway the controller holds: one whose session stands, and one inside its grace period.
  The rows come by name, and a cut keeps the first: `limit` rows, and 512 KiB whatever is asked.

- A gateway row tells the generation its latest session last accepted, and 0 before the first.
  A refusal moves nothing: `GetPolicySpec` tells it.

- It tells the decide streams the gateway holds open at this replica, and the zone and the protocol version its latest `Hello` stated.

- Its `idle_ms` counts from the end of the gateway's last session, and reads 0 while one stands.
  A new leadership term starts a gone gateway's time anew.

- Its `leases` counts the gateway's leases on file at this replica with a side in flight.
  A pair's lease counts one there, where the leases slice tells it as two rows of one id.

- The count is kept as leases are filed and end: reading the gateways reads no lease, and the count is whole whatever the files hold.
  The read holds each deciding thread's file for one lookup a gateway it tells, 4,096 gateways a hold at most.

- A call that asks the leases and the gateways takes each file's turn twice, one after the other.
  The two slices are read at two instants: a lease that ends between them stands in one and not in the other.
  Ask neither on a timer.

- The health, the loads, the sessions' pins, the leases and the gateways are the leader's own state since it took the lead, and none of the log's.

- A standby answers four slices while its `Leader` answer says `synced`: the worker rows, the spec's status, the plugins and the cache index's summary.
  The header names the standby, and its term is the one the standby's log follows.

- A standby's rows and spec status are its leader's, as the log told them: they trail the leader's by the events the standby has not applied yet.
  Its plugins are the ones it was handed itself, and its summary is of its own index.

- A standby refuses a request that asks the health, the loads, the sessions, the leases or the gateways: `UNAVAILABLE`, by the slices' names, with the leader it knows.
  It answers no slice beside a refused one: ask the leader for the slices it refuses.

- A request that names no slice asks those slices too, so a standby refuses it: name the four it answers.

- A standby that is not synced refuses every snapshot as it refuses a watch: `UNAVAILABLE`, with the leader it knows.

- The sessions slice tells where the session keys a call asks are pinned: 128 keys at most in `session_keys`, each a session's value.
  It never tells the whole table, which holds up to 4,194,304 keys.

- A session's value is made of the key, the model's name and the phase.
  The plugin contract states the formula above its `Identity` message.

- The slice named with no key is refused by `session_keys`, and so are keys stated beside other slices' names.
  A key of 0 and a 129th key are refused too.
  With no slice named, the keys stated ask the slice.

- A key tells one row for each pin a decision at the call finds: its preferred worker first, its failover behind it.
  A key the controller does not hold tells none, and neither does one past its end.

- The session rows come in the order the keys are asked, a key asked twice told once, and `limit` keeps the first.
  Models name no session: the slice tells each key whatever models are asked.

- A session row's `idle_ms` counts from the last decision that read its key.
  Its `dp_rank` is the rank its worker's row states, and 0 where that worker left.
  Its `model` reads empty.

- Of a pin restored from a gateway's page and not read since, `idle_ms` counts from that gateway's last request of the key.
  A request older than the replica's clock counts from the clock's start: a lower bound.

- Reading a key holds one shard of the session table for one lookup.
  The read renews no key's idle time and makes no key.

- The pins are the ones this replica's own decisions made, and the ones it restored from a gateway's pages: no entry of the log carries a pin.

- The plugins slice tells a row for each plugin the replica's catalog was handed.
  The rows come in the order the host handed the plugins over, and a cut keeps the first: `limit` rows, and 128 KiB whatever is asked.

- A plugin's row holds its name, the digest of the bytes it was loaded from, its instances, traps, budget hits and declines, and whether its breaker is open.

- A WebAssembly plugin's `instances` are the ones that stand now, and a gRPC plugin's are the streams its threads hold, open or not.
  A gRPC plugin's `digest` is empty and its `traps` are 0: the replica holds no bytes of it, and no call of it traps.

- `budget_hits` are the ones the plugin's breaker counts: a decision whose budget was gone on arrival, and a call or a frame that ran out under the plugin's own bound.
  A gRPC plugin's Busy counts among `declines`, by the stages it declines.

- A plugin row's `state` is empty: a plugin can be asked for no dump yet.
  A stock program loads no plugin, so the stock controller's slice is empty.

- The plugins are each replica's own, a standby's too, and the counts are of the decisions that replica made.
  Reading them takes no lock and holds no decision.
  Models name no plugin: the slice tells every plugin whatever models are asked.

- The cache index's summary is five counts and no row.
  It sums the indexes the workers' cache events write, one a model, and with models named it sums theirs alone.

- It counts the blocks the rows hold, a block two rows hold counted twice.
  Its `workers` are the rows that publish cache events: a rank of a data-parallel engine is a row.
  An index holds 1,024 rows, and a row stated past that is in no count.

- A row heard from is live, or it is resyncing: a replay was asked whose batches have not arrived, or a gap left its set partial.
  A row not heard from yet is in neither count.
  A row that a resync started over reads live until its next batch.

- A row writes the index of its first model alone, so a model's worker rows can outnumber the summary's `workers`.
  The five counts are read a row at a time: they are not one instant's.

- No bound cuts the summary, and it never sets `truncated`.
  It tells this replica's own index: what its streams heard from the workers, before it took the lead and since.

- The summary holds the KV tables' lock for one copy of the rows' ids, then for one lookup a row.
  A request under a policy spec that reads a block can wait for that copy: under a millisecond as measured.
  Never ask the slice on a timer.

**`StepDown`.**

- The leader releases its lease and takes none for one lease duration.
  A replica alone over its lease takes it again at its next step.

- `wait_ms` waits for one standby to hold the log's head, as the call read that head at its start.
  The wait is 30,000 ms at most: a higher value is `INVALID_ARGUMENT`.
  With no successor named, the lease is released when the wait ends, met or not.

- The wait says that one standby held that head.
  It does not cover the writes of its own time, and it does not say that this standby takes the lease.
  A standby that acknowledged the head and left meets nothing.

- The call answers `Ack` once the replica leads that term no more.
  A caller whose deadline runs out first reads `Leader`: the word to the election stays said.

- A `successor` names a standby by its controller id, and the wait is then for that standby alone.
  An unmet wait is `FAILED_PRECONDITION`, by the name and by what the wait found: no stream, or not at the head.
  The leader then leads on.

- A met wait names the successor: each standby's stream ends with the name, behind the release's write.
  That release states a wait of half a renew period (`--lease-renew-period-ms`): 500 ms by default.
  A named `Lease` keeps whole seconds and rounds it up.

- A standby that reads the name waits none of that wait.
  The named one steps at once, and every other one steps one renew period later, as before.
  A candidate that reads no name waits it out from its first sight of the release.

- The election still hands the lease to nobody: each standby takes by its own step.
  The name is the leader's own word that it leads no more, said on every stream behind its release.

- A standby skips the wait only for the release of the leader it followed, seen within one renew deadline of its last look at that leader's lease.

- If the successor is gone, another standby that read the name checks again one renew period later.
  An unsynced one waits two renew periods from its first sight of the release.
  `Leader` says who took.

- Where no standby reads the name, the take comes one look later.
  On a named `Lease` at the default settings it comes two looks later: nobody leads for up to about 3 s, where it was up to about 1 s.

- A standby out of sync with its leader takes two renew periods later still.

- No standby reads the name only where the named one is gone behind the call's wait and no other standby's stream stood at the leave.
  The name rides a stream's end, whatever the lease's store.

- A standby of an earlier build waits the stated wait whatever it reads: it takes as one that reads no name.

- The leader's own id as the `successor` is `INVALID_ARGUMENT`.
  So is a name that no standby can state: one outside letters, digits, `.`, `_` and `-`, or over 253 bytes.
  The refusal does not say such a name back.

- Under one term the first name stands: a later call that names a successor adds none.
  A call with no name can reach the election first.
  The leader then leaves with no name, and both calls are acknowledged.

- A replica that does not lead answers `FAILED_PRECONDITION` and names the leader.
  A replica that stops inside the call answers `ABORTED`.

**`WatchRegime`.**

- The leader sends one frame for each model and zone that holds a worker, at every interval.
  Frames leave by model, then by zone.

- The word counts the overload verdicts over the pair's usable workers.
  It is `NONE` where the overload veto refuses none, `PARTIAL` for some, and `SATURATED` for every one or where the pair has no usable worker.

- A usable worker is one a decision may take before the overload veto: ready, with no open breaker and no liveness veto.
  Workers of every role count in one pair.

- A worker counts once in a pair, however often its registration states the model.
  A worker that states no model is told under its `model_id` label, or under `unknown`.

- `queued` and `headroom` come from the load reports and are as old as the reports.
  `in_flight` is the controller's own count.
  `headroom` is 0 where no report states an admission window.

- `interval_ms` of 0 is the load monitor's interval, one second at the least.
  A shorter interval is raised to it, and one above 60,000 is refused.

- A named model that holds no worker gets one frame with no zone and the word `SATURATED`.

- A principal holds four streams.
  The stream ends `ABORTED` when the replica stops leading.

- A new leader's first frames hold no load report: its load monitor starts when it takes the lead.
  Each reads 0 in `median_report_age_ms`, `queued` and `headroom`, as a full pool's fresh report may.
  Reports return with the monitor's first poll: polls are its interval apart, 10 seconds by default.

**`Replicate`.**
A standby dials the leader's advertised host at the same fixed, nonzero replication port on every replica.
For cleartext, use `--identity-as-told replication` on a trusted network.

TLS replication requires `--tls-cert`, `--tls-key` and `--replication-client-ca` on every replica.
Both replicas present their server certificates and verify each other's chains against the replication CA.
The standby checks the leader's advertised host, and the leader ignores `x-smg-principal`.
The standby's leaf certificate must list `ReplicaHello.replica_id` exactly, including case, as a DNS or IPv4 subject alternative name.
Without its own ID, a replica can [accept standbys during an upgrade](run-as-a-service.md#6-run-more-than-one-controller) but makes no outbound replication calls.

Under a shared lease, a replica without a replication credential warns and reports `smg_grand_central_replication_off` as 1.
It takes over without the leader's workers or spec generations.
If a dial fails, the gauge stays at 0 and the standby logs the cause.

A standby leaves its stream at once when its lease names another leader or another term, unless the lease records the take the stream's first frame stated.
A release under the same term leaves the stream open so the leader can name its successor.
The standby leaves after 3 s without a frame.

A request to restore, a rejected event, an unread value or a lease that names another take ends sync immediately.
A stream that only breaks keeps the last frame until the sync bound lapses, and the next stream resumes from the standby's place.
After a request to restore, the standby regains sync once it has restored the whole snapshot and applied the log through the leader's head.
[Replication](guarantees.md#replication) explains which rate-limit counts cross a takeover and gives the failover bounds.

### A pushed policy spec

Where a controller pushes its policy spec over a session, `apply_pushes` reads each push and has it put in force on the engine a host keeps beside the link.

- It runs until its future is dropped, and ends nowhere else.
  Spawn it with a clone of the link.
  A panic of the host's function unwinds out of it.

- The check and the host's function run on the thread that polls it, and a check takes tens of milliseconds.
  Poll it on a blocking thread to keep the request threads free.

- Race a reader on a blocking thread against your shutdown signal: a blocking task cannot be aborted, and a runtime's drop waits for it.
  Look at the signal first: the call yields once behind each push, so the race ends behind the push in hand.

- A host under a [`LinkKeeper`](#a-keeper-of-the-link) writes neither the thread nor the race.
  The keeper's `read_pushes()` starts that reader, and its `stop()` ends it.

- Each push takes the pass every other source's spec takes: the size bound, the format, then the validator over the host's stages and denied header names.

- Each hello of the link states the digest of the engine's spec in force.
  A hello states a settings digest only once the host names its breaker settings (`Link::state_breaker_settings`); a keeper names them from its `Objects`.

- A pushed spec runs under the next generation number of the host's own engine, whatever number its bytes write.
  The number the controller pushed it under goes back in the answer and into the link's later hellos, and nowhere else.

- A spec the engine runs already is answered as taken and is not applied again.
  The test is the spec's digest, never a number.

- One such spec is applied once more: one whose `share: auto` stands as one host alone, pushed over a catalog that says `stating_hosts()`.
  Its `auto` follows the count from there.

- Any other spec is handed to the host's function with the generation it validated into.
  A host with nothing to do around the apply passes `|_, spec| engine.apply(spec)`.

- A push that the pass or the host's function refuses is answered as refused, in the refusal's own words.
  The spec in force stays, and nothing is tried again: the controller's next push is the retry.

- Use one reader a link.
  It reads one push at a time.
  A reader that starts behind a push reads the last one first, and a push another replaced unread is answered by nothing.

- The reader states the controller's count of gateways to the engine, by `InProcess::set_hosts`.
  It states the count the link read last, then each one that differs.
  Under `share: auto` the engine decides what its controller leaves to it at one part in that many.

- At a push the reader states the count of the push's own frame first, so the spec goes in force under it.

- A controller of an earlier build states no count, and its `Welcome` shows it.
  The reader states one host to the engine from that `Welcome`: the gateway takes the whole.

- An engine that holds no count reads `share: auto` as a part of nothing: [Admissions](policy-spec.md#admissions) says what it answers.
  It holds none while a controller that states its count has stated none yet: one grace period behind its take, and one pass of its sweep.

- Where a session ends ahead of its count and no controller welcomes the next, the reader states one host a grace period later.

- A pushed `share: auto` follows that count over a catalog that says `stating_hosts()`.
  Over one that does not it reads as one host alone, whatever the reader stated.
  A host that calls `apply_pushes` itself says the word on its catalog.
  A keeper's `read_pushes()` says it for its host.

### Health and admin

- The controller exposes the gRPC health service on each gRPC listener.

- The admin listener serves `/liveness` and `/health` even while draining.

- It serves `/readiness`: 200 for a leader and a ready follower, 503 otherwise.

- It serves `/version` and `/metrics`.

[Controller protocol](../contracts/grand_central.proto)

## Holding a decision

A host that decides in process calls `DecisionGuard::decide` with its door.
A host with the `follower` feature can share a `Link` to a controller and ask for the same kind of handle.

```rust
let now = Instant::now();
let mut handle = DecisionGuard::<&InProcess>::asked(&link, &request, now, budget).await?;
```

**Budgets.**

- Give the controller time to decide in `request.facts.budget_micros`.
  On the wire, zero means that time is spent.

- A request built for the door states no budget with 0, so set one before you ask.
  The handle answers a zero budget `DecisionUnavailable::Late` before anything is sent.

- A request that states a hard demand (`Constraints::demands`) states it on its frame, over a session of protocol 3 or 4: the two this build's hello offers.

- Behind the budget's test, a request that states one over a session welcomed on any other version is answered `DecisionUnavailable::Unsent` before it is sent.

- So is a request that names a decode call's lease (`DecideRequest.decode_of`), by `decode_of`.
  A controller that welcomes outside the offered range may predate the word.

- The separate `budget` is how long the link waits for the answer.

- The handle counts the time to dispatch and the lease's dispatch span from `now`.

**Demands.**

- Each frame carries `Constraints::demands` in `DecideRequest.demands`.
  Before any stage runs, the controller checks them against each registration, including `WorkerFacts::demand_facts` and labels.
- A worker keeps its id when its registration changes.
  The next decision after the registration succeeds sees the change.
- `WorkerSpec.vision` says whether a worker takes images.
  Only the runtime whose encoders push their output checks this on decode.
  A gRPC request can require vision on the prefill alone or let a compatible decode use the prefill's media identity.
- Workers processing references must support the requested pipeline, hints and image detail.
- The input and completion budget must each fit the worker's stated window.
  A worker that states no window remains eligible.
  A prefill checks only the input.
- `Demands.cache_salt` and `Demands.extra_key` say which fields the worker and its wire must support.
  The values stay at the gateway.
- `Demands.realtime` requires the worker's registration to carry the label `realtime=true`.
- Older controllers ignore fields they do not know.
  The host checks the workers they return.

**The body's size.**

- A handle's own ask states no size of its request's body (`DecideRequest.body_tokens`).
  A limit of tokens then charges that request one request and no token.

- The placing call states it: [Placing a request under a controller](#placing-a-request-under-a-controller).

**A pair's later decode.**

- A request that states a later decode (`Constraints::decode_later`) states it on its frame, over a session of protocol 3 or 4: the two this build's hello offers.

- The controller then issues the prefill's lease alone.
  `decode_chosen` answers `true`, and `dispatched_decode` books the decode at its send.
  A decode never sent leaves with its prefill.

- Over a session welcomed outside the range its hello offered, the frame states none, and a controller that predates the word reads none.
  Either issues both sides.
  `decode_chosen` answers `false` for both, and the handle does not tell them apart.

- The word is the host's own to state.
  A single request that states it is held as a single.

- An encode request that states it is declined under `decode-later` where its decode is held to images, or where a part of its demand is left to its encoders.
  Ask such a request again with no word.

- A handle asks its decode again over its link with `asked_decode`, once its prefill is sent.
  The frame names the handle's lease (`DecideRequest.decode_of`), and a pick moves the handle to the first of its targets that names the held prefill.

- With no pick the first answer's decode is sent.
  `decode_chosen` answers `true` where no issue stands: the host may ask again.
  It answers `false` where the side was given up: a lost answer, a late pick, or a pick none of whose targets names the held prefill.

- `decide_decode` is the engine's own call, and refuses a linked handle as not chosen.
  The placing call asks a decode again in two halves: [Asking a pair's decode again under a controller](#asking-a-pairs-decode-again-under-a-controller).

**Reports.**

- Use `take` to choose a target, then say `dispatched` and `completed`, or `released` if the request is given up.

- For a pair, use `dispatched_decode` for the decode and name each side in its completion.

- Dropping a handle gives up any sides still owed.

- A linked handle reports on the session.
  On a session that stands, the controller ends the lease's side with the outcome, where that side still stands.

- The controller's session rule covers leases when the link ends.

**What a linked answer holds.**

- Linked targets carry worker ids and ranks.

- Candidate positions stay with the controller.

- A shed keeps its stage where that is one a demand sheds under: `wires`, `vision`, `references`, `pipeline`, `cache-partition`, `context-window`, `decoding` or `realtime`.
  Any other stage reads `controller`, but for six names of the engine's own.

- A shed keeps those six names too.
  `binding` is for a request that no binding takes, and `target-worker` for a request whose named worker cannot take it.

- `decode-later` is for an encode request whose later decode is declined.
  `profile-override` is for a request that names a profile its binding cannot take.
  `admission` is for a request shed at an admission's cap.

- `admission-limit` is for a request that a limit of its admission refuses, and the shed keeps its retry hint.

- An answer the handle cannot read returns `DecisionUnavailable::Unsent` and the link releases its leases as late.

- A queue that no asker reads is given up by its ticket, as a pick is given back by its lease.
  So is the queue of an `Asked` that is dropped unplaced.

- A ticket that a request of the host still holds is not given up: that request asks again with it.

- The caller handles an unanswered request.

## Placing a request under a controller

A host that keeps the controller's workers as its own worker objects has one call for a request.
It stands in two halves around the wait, each with the `PlaceRequest` the host fills for `InProcess::place`:

```rust
let asked = engine.place_asked(&link, &objects, &request, wait).await;
// The request is not `Send`: state it again behind the await.
let placement = asked.place(&request)?;
```

**The first half.**

- It makes the request under the host's own policy spec, as `InProcess::place` does, and sends its frame over the link.

- `wait` bounds the wait for the answer, and is the time the frame gives the controller to decide.

- The future holds the frame and nothing of the request, so a handler that awaits it stays `Send`.

- The frame names each tried worker by its row id, which the host's `Objects` holds.

- The ask goes under the request's own id.
  A request with none goes under the id its host states for it, or else under a number of the call's own.

- The frame states the size of the request's body in tokens (`PlaceRequest::body_tokens`), over a session of any protocol, and none where the request states none.
  A limit of tokens charges that size where the controller counts the request.

**The second half.**

- It takes the answer's first target whose worker stands in the request's list, is ready and passes the route's own rule.

- The worker is the host's own object for the target's row.
  A row the watch has not told yet is passed over.

- A worker's place in a list of more than 21 workers is looked up by its object's address, with no walk of the list.
  The list's cell keeps the places: a map of under 40 bytes a worker, made by the list's first answer and never written again.

- A pair's target needs both its workers, each in its own list.
  It also needs the host's own word of the pair: the places a side may take, the host's vetoes, its pair classes and its admission.

- Where the host turned the saying on, a target passed over for the host's own circuit breaker says the host's veto of its worker.
  It says it only where another worker stands.
  A pair's side, a decode call's decode and an encoder say theirs alike.

- Another worker stands where it is ready by its status and the host dials it.
  It states every wire the refused worker states, and the link holds no veto of any kind on it.

- The list the target was found in is read.
  For a worker of several models, so are each model's workers of its role in the holder's registry.

- A veto the host says itself can land on the other worker while the breaker's stands.
  The list is then empty for the host, and the controller sheds its requests of the list until a veto ends.

- The host's link keeper lifts the veto behind an event of the worker it lays, once that breaker lets a request through.
  A host that holds a bare link lifts it itself, by a veto of length zero.

- A breaker that lets a request through with nothing told of its worker leaves the veto standing.
  Until its end the controller sheds a request that the refused worker alone can take, by a demand its frame states or by its binding's labels.
  The host's own engine would place it.

- A worker the veto would leave alone says nothing: the controller answers it on, and each such target is passed over.

- A target passed over for its status or for a missing object says nothing.
  Neither does one the route's rule refuses while its breaker lets it through.
  A worker both refuse says the breaker's veto.

- An encode request's items go to the encoders the answer names beside its pair.
  Each must stand in the host's encoder list, be ready, and take the items by the host's own word of it.

- A placement that names an encoder says the controller the encode side's dispatch at this call, and the host says nothing for it.
  The controller keeps the pair's lease from there while the encode runs, however long it runs.

- The placement holds the controller's lease, so its `sent` and `ended` reach the controller over the link.

- Its `profile` reads `controller`, and its `id` is the host's own id of the worker.

- A controller's shed is the request's answer, as the engine's own shed is.

- A controller's queue is the request's answer too.
  A host that holds requests reads its ticket (`Unplaced::Held`), waits for its turn (`InProcess::turn`) and asks again with the ticket (`PlaceRequest::ticket`).

- Each ask says whether its host holds requests (`DecideRequest.holds_requests`).
  A host that holds none is issued no ticket: its controller sheds the request where it would hold it, under `admission`.

- A host that waits between the two halves reads `asked.refused()` first: `true` for the controller's shed or its queue.
  The host then places at once, and that answer is given ahead of the wait.

**What the host decides itself.**

- The host's engine decides the request, as `InProcess::place` does, where the controller gives no answer in time.

- A request that states its controller's ticket keeps the ticket there.
  `Asked::place` answers `Unplaced::Held` again, with the wait the ticket has left.

- The wait on a kept ticket ends as a turn does where a session stands on the link, or behind a `Busy` answer's retry time.

- It ends one second behind a refusal that names no time, and behind an ask that was not sent.
  The wait its host gave the ask sets no pace.

- The host's engine decides such a request where a later ask would not leave either, and behind the host's close.
  The ticket is then given up by name.

- The ask of such a request waits for its answer as long as the ticket has left, where the host's wait is shorter and not zero.
  A late answer then means that the ticket's wait is over, and the request is refused with its retry hint.

- One more request waits: a first ask with no answer, of a band the host's own spec holds.
  `Asked::place` answers it a ticket of the host's own (`Unplaced::Held`), which waits its band's longest wait at most.

- That first frame states the band's longest wait, and the ticket keeps the ask where no answer came inside the host's wait.
  The ticket's wait counts from that frame, so the two are one wait.

- The ticket's turn then comes at once, and the ask that states it sends no frame: it waits for the first frame's answer.
  So an answer behind the host's wait is placed, and the controller's limits charge the request once.

- Where the kept ask ends with nothing decided, the request asks again by a new frame, which states no ticket.
  The host's engine counts the request and its ticket in the admission's series, and the controller counts the request once a frame.

- `Asked::unavailable` says why no answer came, and is read ahead of `place`.
  It answers the link's own `DecisionUnavailable`, a record that may grow.

- Its causes: a late answer, an ended session or none, a request the link did not send, an answer it could not read.
  One more is a controller that left the request to its host: `Busy`, under its code.

- It answers `None` for an answer that is held, and for a request the call does not ask.

- It also decides where none of the answer's targets can be sent to.
  The answer's lease is released first.

- It also decides where the answer's lease is past its dispatch deadline at the second half.
  The lease is released first, as abandoned.
  The deadline counts the answer's span from the instant the ask left.

- `Asked::place_saying` is `place` with a word beside its answer for those two: `GivenUp::NoTargetHeld` and `GivenUp::PastDeadline`.
  A host counts or logs by it.
  The enum may grow.

- The word is of an answer that picked.
  It is `None` for an answer placed, for a shed or a queue, and where no answer was held.
  A pick given up for an encode request's tables that turned says `GivenUp::NoTargetHeld`.

- `InProcess::place_by` is one placing call for a host that may hold no answer.
  With an answer it is `place_saying`.
  With `None` it is `InProcess::place`, and it says no word.

- Every build of the engine in process declares that call.
  Where no client is built, the answer's type has no value: a host writes its placing path once.

- A request the host's engine decided tells the controller each side's end: a `Completed` under an id of the host's own, with no `Dispatched` ahead of it.
  It names the controller's row of the worker that served.

- That tell is best effort.
  It goes to a session that stands and whose queue holds less than half its bound, and is dropped otherwise.
  It never waits, and a dropped one is counted nowhere.

- A request tells nothing where no session stood at its ask, or none stands when it is placed.
  Neither does an encode side, nor a worker the host holds no row for or has since replaced, nor a side that ends with no outcome.

- A request the call does not ask keeps no word of its link.
  It tells where a session stands when it is placed.

- A controller counts a tell by the rules of [a request's end](#what-each-call-does).

- The placement owes each end until its side ends (`Placement::owes_events`).
  A host that keeps the sides of a placement that owes keeps this one's, and the outcome a side's handle reports is the one told.

- A decode the host's engine takes again by the decode call's second half is told too.
  `Placement::decode_placed` reads the row of the decode taken, and its end is told under it.

- The placement's own call (`Placement::decode_again`) reads no row: nothing is told of the decode it took.
  A host under a controller asks its decode by the two halves.

- A host that keeps the answers a load guard is made from asks by the decode's answer: `Placed::decode_asked`, then `Placed::decode_placed`.
  Each lends the answer's side to the host's call and holds its lock for that call alone, so no lock crosses the wait.

- Each call sends the controller one request with its hard demands.
  The gateway checks the answer against its local rules.

- The call asks for a single request, for a pair and for an encode request, including one that names its worker.

- A request with items beside facts or classes of another length than their list is not asked.
  The host's engine declines it.
  Where they turn so across the wait, the answer is given up, whatever it says.

- A pair states the later decode where its request asks its decode again and the host's policy spec picks the decode behind the prefill.
  The session must be of protocol 3 or 4.
  Its decode then stands chosen, and the controller books it at its send.

- A handle its host asks by itself states its request's own word over such a session: [Holding a decision](#holding-a-decision) has its rule.

- Its decode call stands in two halves too.
  The next section has it.

- A request that names its profile is asked with `InProcess::place_asked_overriding`, which takes the name.
  `place_asked` is that call with an empty name.

- The answer keeps the name.
  Where the host's engine decides the request, it decides by the name, as `InProcess::place_overriding` does.

- A name over 256 bytes crosses in no frame.
  The host's engine decides that request.

- An `Asked` that is dropped unplaced releases the answer's lease.

## Asking a pair's decode again under a controller

A pair whose decode stands chosen can ask the controller for its decode behind the prefill's answer.
The call stands in two halves around the wait, on a `Placement` and on a pair's decode `PlacementSide`:

```rust
let asked = placement.decode_asked(&objects, &request, wait).await;
// The request is not `Send`: state it again behind the await.
placement.decode_placed(asked, &request)?;
```

**The first half.**

- It reads the call's turn as `decode_again` does, and sends a frame that names the pair's lease.

- The future holds the frame and the link.
  It holds nothing of the request and no lock of the pair.

- Until the second half, `decode_chosen` answers `false` and a second first half is refused.
  A send of the decode there says nothing, and the second half then refuses the call.

- For a placement the host's own engine made, it asks nothing.
  The second half is then `decode_again`.

- A placement a controller's answer made has these two halves alone.
  `decode_again` refuses it by name, where `decode_chosen` answers `true` too.

- A session welcomed outside the range its hello offered is sent no decode call.
  The link reads the protocol of the session that takes the frame, as it queues it.

- The frame states the profile the pair's request named, as the host's spec in force writes that name.
  A lease keeps no name.

**The second half.**

- It takes the answer's first decode that names the prefill that was sent and stands in the request's decode list.

- That decode must be ready, pass the route's own rule and pair with the prefill by the host's own word.

- The placement's `decode` is then that worker, and its send books it.

**With no decode taken.**
The placement keeps the first decision's decode, and the host sends it.

- The frame did not leave, the controller refused the call, or its decision placed nobody.
  The decode then stands chosen again, and its send books it.

- A controller takes a call only once it has read the prefill's dispatch.
  The dispatch rides the session and the call the decide stream, so a call sent right behind the dispatch can come first.
  It is then refused, and the host may ask again.

- The frame left and no answer was read, or none of the answer's decodes holds.
  The side is then given up: the send says nothing, and the controller counts no request on that worker.

- The answer is past its dispatch deadline at the second half.
  The side is given up the same way, and its release says abandoned.
  The deadline counts the answer's span from the instant the call's frame was written.

- A session that ends under the call gives the side up too.
  Its frame may not have left: the link cannot say which.

- A `DecodeAsked` that is dropped unplaced gives the side up the same way.
  Another placement refuses it by name, and it is then dropped.

- `decode_placed_saying` is `decode_placed` with a word beside its answer, on both holders, for a pick given up.
  `GivenUp::NoTargetHeld`: none of its decodes holds.
  `GivenUp::PastDeadline`: it is past its deadline.
  A host counts or logs by it.

- Every other answer says `None`: a decode taken, a frame that did not leave, a refusal, a decision that placed nobody and a lost answer.
  A call refused by name says `None` too, though what its answer issued is given back.

- The order is `decode_again`'s, for the two halves together.
  On a pair's sides, a prefill's end still waits for the decode side's send, for a side given up too.
  One that comes behind that send is said when it comes.

## Following a controller's workers

With the `follower` feature, a host can keep a copy of the controller's worker rows in a `MemoryStore` through a `Watcher`.

- `Watcher::new(store, objects)` takes the store and the host's `Objects`, and the watcher writes each row through them.
  So a change's worker object stands when the event that told it returns, and a snapshot's rows stand when its last page does.

- A snapshot that names a worker's address under another id lays the new row's object in the standing one's place, where the host dials that worker.
  Its registry replaces the object and removes nothing, so every model keeps its workers through the snapshot of a controller started anew.

- The object laid so takes the standing one's running state: a request in flight at the address still counts on its worker.
  Its status is of that state: where the snapshot tells another that is not `Pending`, the registry tells the change behind the replacement.

- A drain's mark that the snapshot does not tell does not pass on: the object laid so starts `Pending`, and no event tells that.

- One change that tells a worker's next life lays its object so too: the registry replaces the standing object and removes nothing.

- A next life's circuit breaker passes on with the running state, where its settings are the same.
  A breaker that is open goes on trial when the next life turns ready.

- A next life that starts pending reads pending in the replacement that the registry tells, with its probes counted anew, and no status is told ahead of it.
  Another worker's next life starts so, and one behind a drain.

- A watcher's snapshot starts every row that it lays and tells `Pending` so too, under another id or under its own.

- A drain's mark stands where the standing object is the row's own, or one that another writer of the registry left.
  The replacement then reads `Draining`, and the `Pending` status follows it.

- A row that stands as the snapshot tells it is not laid: its status follows, and its probe counts stand.

- Use `Watcher::open_on(&link)` to take the snapshot and the changes that follow it over the link's channel.

- A watch tells every row, also one that names another gateway as the one that dials it.
  A watcher opened on a link tells the holder its own gateway, so such a row gets no worker object in the host's registry.
  The row stays in the copy.

- A watcher opened with `Watcher::open` tells the holder no gateway, and every row gets its worker object.

- The watch opens within the same five-second bound as `Client::watch_workers`.

- Once open, it has its own stream, so the link can answer asks and carry reports while the watch waits.

- Use one link for the gateway id.
  A second session with that id takes the first one's place.

A watch can outlive the link.
A host that follows only while the link stands can wait for either to end.

```rust
let mut following = watcher.open_on(&link).await?;
let end = loop {
    tokio::select! {
        biased;
        () = link.closed() => break None,
        event = following.next() => match event {
            Ok(true) => {}
            result => break Some(result),
        },
    }
};
```

`None` means the link ended.
`Some` gives the watch's own end.
`Link::ended()` gives the cause once the link ends, until its next session opens.

- A closed send queue can refuse an ask before its stream reader sees the end.

- A report with no session to take it waits for the link's next session.
  The line holds 32,768 reports, and a full one drops its oldest.

- A full report queue ends the link at once.

**Opening the watch again.**

- Drop the stream before opening the watch again.

- The watcher asks for changes after the last event it took, or for a snapshot if it has no place.

- A controller that starts again can hold a watch that asks for changes: the stream stays silent, and the store keeps its rows, until that controller's list is proven.
  The watcher is then told to start from a snapshot.
  `WatchWorkers` under [What each call does](#what-each-call-does) says when.

- When a link ends, the host opens its next session with `Link::redial`, which sends the reports that waited first.
  A completion that waited the grace period or longer goes as an expired release.
  A new `Link` holds none of them.

- An ended link lets its channel go, and `Link::watch_workers` on it answers `Error::LinkEnded`.

**A watch that starts from a snapshot.**

- Its last page puts the rows into use through `MemoryStore::watch_from`, and their worker objects with them.

- A worker still present, with the same facts and revision, keeps its object.

- The watch carries worker rows and their status.

For example, the watch may start again while a request is running.
Its lease stays on file.

- If its worker is still present, the request still counts toward that worker's in-flight total.
  The worker keeps its gateway vetoes.

- If the worker has left, the lease ends when the host reports the request's end.

- A worker still present keeps its session pins through the snapshot.

### A keeper of the link

`LinkKeeper::start` does the following and the dialing above in one task, for a host that asks a controller for its decisions.

- It takes the settings of the dial, the store, the host's `Objects` and a function it calls after each event the store takes.

- `PemFile::check_as_root()` reads a root file once, for a host to call at its start, ahead of the first dial.
  It refuses a file nobody can read, one with a block that does not decode, and one that holds no certificate: under such a root every dial fails.

- `link()` is the host's one link, there from the start.
  With no session standing, an ask on it answers `DecisionUnavailable::Ended` and a report waits for the next session.

- The keeper opens the watch on the link's channel, so one session stands for the gateway id.

- Behind each event of the watch it tells the link the key of a worker that entered the list or left it.
  The link's next `Hello` states that key beside the worker of a lease and of a pin, for [a controller that lists the worker under another id](guarantees.md#when-a-gateway-meets-a-new-leader).

- After a session ends or a dial fails, the keeper retries the same link at the next address.
  The wait starts at 250 ms and doubles up to five seconds.
  For 30 seconds the wait is capped at one second, then doubles from there.

- Those 30 seconds start with the keeper, and again at the end of a session that stood five seconds.
  A session that ended sooner behind its welcome starts none.

- The first wait that is cut so is longer by a part of a second from the gateway's own name.
  One controller's gateways lose their sessions at one instant, and dial at instants of their own from that wait on.
  No wait is longer than the doubling makes it.

- When a replica names the leader, the keeper tries that leader at once without advancing through the list.
  After two redirects in a row, it waits before trying the next listed address.

- The wait starts again at 250 ms once the watch tells an event at a place.
  A quiet fleet tells none, so a session opened again with no change keeps the last wait.

- A watch that fails while the session stands opens again on that session, behind the wait a dial takes then: cut at one second inside the 30 seconds.
  The asks the session carries go on.

- Those 30 seconds start once more at each word of the controller that it no longer leads, however short the watch stood.
  A leader whose lease renewal lands late ends each watch so and leads again with its next: the keeper asks once a second, then less often.

- A watch that the controller tells to start again opens again at once, one time, and asks for a snapshot.
  A second such word in a row waits, as does every other watch that ends before it tells an event at a place.

- `has_first_snapshot()` turns true at the first snapshot's last page and stays true.

- `under_controller(objects)` hands a cell with what the host's requests ask through: the keeper's link and the host's `Objects`.
  A request takes its own from the cell with `get()` and keeps it until its last report.

- `read_pushes()` starts the reader of [a pushed policy spec](#a-pushed-policy-spec) on a blocking thread, with what `apply_pushes` takes.
  Call it once: a second call starts no reader, drops its function and logs one warning.

- `stop()` is the host's one call at its leave, and it keeps this order.
  It empties each cell first, so a request behind it asks no controller and its host decides it.

- Then it ends that reader and waits for it, for one push at most: a push that waits behind that one is not read.
  Then it ends the task.

- A session that stands ends with the link's last clone, so a request in flight still reports its end.
  A clone of `link()` that the host keeps for long holds the session up past the stop: the cell is the clone that goes there.

- A keeper that is dropped without `stop()` empties its cells and ends both without the wait.
  The reader does not hold a runtime that ends.

## Worker credentials

A worker object built from a membership row carries no credential, and no row, log or watch holds one.

- There are three exceptions, and each is a host's own.

- The stock controller hands the object of each row its discovery made [the worker key](#the-worker-key) of its start.

- It hands the same objects a client that presents [the client identity](#the-client-identity) of its start.

- A host can hand the holder its own HTTP clients, with `Objects::with_http_clients`.
  Each object that dials over HTTP takes its client from them, whoever made its row.

- Where the host built those clients with a client certificate, every such worker is presented it.
  The SMG gateway builds them with none: it did not write the list it follows.

- The stock controller hands its own too, built with no client certificate and no private CA.
  A worker its discovery did not find takes its client there, and so does a found worker where the start gave no client identity and no CA.

- So the controller's HTTP workers hold one client and one connection pool where the start gave no client identity and no CA.
  Where it gave either, they hold two: the found one and its own.

- The controller's clients give a connect 10 seconds, so a worker whose connect takes longer fails its health check.
  A worker object builds its own client only where the controller's clients build none.
  A warning says so, once a process, or at each build of a found worker's object.

- A host built with `worker-host` has no door that gives its worker objects a key.
  Its registration line, `worker_host::registration_into_store`, keeps none.
