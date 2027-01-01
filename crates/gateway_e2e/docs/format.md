# The cell file

Every word of `cell.yaml`: the mock workers, the traffic script and the expected answers.
The [README](../README.md) shows a whole cell, and how to write and run one.

## The top of the file

| Word | What it is |
|---|---|
| `shows` | What the cell shows, in one sentence. |
| `gateway.args` | Words added to the gateway's command line, starting with a flag. A flag the harness sets itself is refused. |
| `workers` | The mock workers, each a process of its own that speaks HTTP or gRPC. |
| `workers[].name` | The cell's own name of the worker: small letters, digits and dashes. No worker is named `n`, which is the placeholder of a request's number. Nor is one named `since`, `until`, `each` or `fleet`, the words a map of counts by worker holds beside the names. |
| `workers[].args` | Words added to that mock worker's command line: how the worker behaves. The mock worker's README lists them. A flag of an address, a port or a count of listeners is the harness's and refused. |
| `workers[].wire` | `http` or `grpc`: the wire the worker speaks. Unwritten, `http`. Every worker in a cell speaks one wire. Over `grpc`, a send `to` a worker is not supported yet, and an open send with a `body` is supported only for a single-request body on `/v1/chat/completions` or `/v1/completions` (no batched prompts, no non-object body, and no `n` other than 1 on disaggregated workers). |
| `workers[].tokenizer` | `local` or `remote`, on `grpc` workers: unwritten (`local`), the harness passes the fixture directory to both worker and gateway; `remote` omits `--tokenizer-path` on the gateway, keeps the fixture on the worker for local tokenization while advertising an absent path in `GetModelInfo`, and serves the fixture archive on `GetTokenizer`. Refused on `--grpc-wire trtllm`. |
| `workers[].role` | `single`, `prefill`, `decode` or `encode`: the part of a request the worker serves. Unwritten, `single`. A cell with `prefill` and `decode` workers starts each mock worker with `--worker-type` (and a bootstrap port on `prefill`) and starts the gateway with `--pd-disaggregation`, `--prefill` and `--decode`; adding `encode` workers (over `wire: grpc`, with bootstrap ports) starts the gateway with `--epd-disaggregation`, `--encode`, `--prefill` and `--decode`, and `received` reads their `encodes` count. Under `controller`, the harness instead writes `worker_type` and `bootstrap_port` into `workers.json` and starts `smg-grand-central` with `--pd-disaggregation` or `--epd-disaggregation`. Mixing `single` with disaggregated roles, HTTP `encode` workers, and missing starting roles are refused. |
| `workers[].ranks` | The worker's data-parallel ranks, 2 and up. Not supported yet. |
| `workers[].provider` | `openai`: the harness registers the worker as an external provider's, under the model that its `--model` argument names (`mock-model` with none). It needs `joins: later` and, for the gateway to pick a router by the request's model, `--enable-igw` in `gateway.args`. With `wire: grpc`, a `role` or `controller` it is not supported yet. |
| `workers[].joins` | `at-start` or `later`: `later` starts and registers the worker at a `join` step. Unwritten, `at-start`. |
| `controller.replicas` | The names of the controller's replicas, the first one leading at the start. One replica runs: the leader, a process of its own. A second is not supported yet. No worker bears a replica's name: a step that names a process reaches the replica of that name. See [the controller bed](deployment.md). |
| `controller.copies` | `false`: the standbys copy nothing of the leader. Unwritten, they do. Not supported yet. |
| `controller.dial` | The replica the gateways dial. Unwritten, the last one. Not supported yet. |
| `gateways` | The gateways' names, each a process of its own. Unwritten, one gateway named `gateway`. Under `controller`, `[]` runs a standalone controller with no gateway: `join` returns once the discovery file is written (so the script must wait on a controller metric), and `leave` and `replace` are refused. No gateway or controller replica is named `each`. |
| `not_under` | Neighbouring spec files in the cell's folder under which the cell's expectations must fail: each names `file` (a plain file name other than `cell.yaml` and `spec.yaml`, differing from `spec.yaml`) and an optional `why`. Refused alongside `spec` steps. Entries with axis keys (`mode`, `wire`, `gateways`) are not supported yet. |
| `script` | The traffic, step by step. |
| `expect` | The expected answers. |
| `mutants` | Deliberate breaks under which the cell must fail, run by `gateway-e2e mutants`. Each entry names a plain `name` and a `spec` merge patch applied to `spec.yaml`. See [cell mutants](mutants.md). |

The harness starts the gateway with the cell's spec and the workers' addresses.
It also asks the gateway to name the worker of each answer in a header, and to read the workers' load reports every 100 ms.
Under a controller, the gateway gets the controller's address in place of the workers' addresses, and the controller reads the load.
For a cell that leaves requests to the gateway open, it also holds the gateway to one attempt a request, with `--retry-max-retries 1`: such a cell cannot read what a gateway does at a second try.
With no retry, the gateway streams each request's body to the worker unread, where it reads the body whole otherwise.
A cell holds which path it takes with the metric `smg_router_request_body_path_total` and its label `path`.
That cell names no `--retry-max-retries` of its own, or it is refused when it is read: the gateway takes no command line that holds the word twice.
Every other cell's gateway retries as the gateway's defaults and the cell's own words say, and a worker then counts each try.
A cell cannot turn the gateway's own key on yet.
The harness reads the gateway's worker list with no credential, so such a gateway would never read as up.

## The steps of `script`

Each step is a map of one key: `send`, `wait`, `until`, `state_load`, `health`, `fault`, `mark`, `join`, `leave`, `restart`, `replace`, `kill`, `pause`, `resume` or `spec`, or one of the keys of the last table of this section, which are not supported yet.

**`send`** sends requests.

| Word | What it is | Unwritten |
|---|---|---|
| `as` | The name the expected answers call these requests by. | Required |
| `to` | A worker's name: the requests go to that worker itself, past the gateway. Refused with `via` or as `null`. A send `to` a `prefill` or `decode` worker is not supported yet. | The gateway |
| `count` | How many requests. | `1` |
| `at_once` | `true`: the requests leave together. The requests of an open send always leave together. | Each leaves when the one before it was answered. |
| `open` | `true`: the requests stay open, and no answer is read. The script goes on when the workers have counted them. | The script waits for every answer. |
| `held` | `true`, on an open send to the gateway: the gateway holds the requests. The next step is an `until` of a metric that waits for them, or the cell is refused. | The step waits for the workers' count. |
| `path` | The route. It begins with `/`. | `/v1/chat/completions` |
| `method` | `POST` or `GET`. A `GET` send takes neither `body` nor `prompt_tokens`. | `POST` |
| `headers` | Headers of each request. | None |
| `prompt_tokens` | The prompt's size in tokens, for the chat the harness writes. | A prompt of one word |
| `body` | The body of each request. A `null` that is written is sent as `null`. | A short chat for the model `mock-model` |
| `via` | The gateway the requests go to, by name: one that `gateways` names. Refused with `to` or as `null`. | The first gateway |
| `cancel` | `{ after_ms }` or `{ after_events }`, on an open send to the gateway: when the client drops each request. `after_events` asks for a streamed body (`body.stream: true`). | Requests stay open until the cell ends |
| `ends` | A list of `{ status, code }`, on an open send: non-success outcomes with which an open request may end by itself (`code` optional, matched against `error.code`, or `x-smg-error-code` when a JSON `error` object omits `code`). | None |

`at_once` may also be a number, the most requests in flight at once; that is not supported yet.

A send states `body` or `prompt_tokens`, not both, and `to` or `via`, not both.

A held request reaches a worker when the gateway lets it, at any later step.
So the `until` behind a held send first waits for the count of requests held, `smg_policy_admission_requests_total{result="held"}` over every admission, to rise by the send's requests since before the send.
Its `metric.of` names the same gateway as the send's `via` (both default to the first gateway), and never `each`.
It then waits for the value it names, read on pages scraped after that rise: the gateway writes the held gauge before the counts, so the page that shows the rise may show no queue yet.
That count only rises, so a request that leaves the hold as another comes does not hide the new one.
And nothing behind a held send reads a worker's count: an open send that is not held, a send to a worker itself, a `restart`, a `replace`, a `kill`, a `received` entry, and EPD `in_turn: true` or `encode` `answers.worker` checks on a send after it are refused there.
A request is decided and placed before its answer and before a worker counts it, so the script's end orders what `expect` reads, except for a held request.
A held request can be placed after the script's end, and its placement moves the body path, the pick, the send to a worker, a ticket's end and the held gauge.
So behind a held send, `expect` reads only the counters a decision moves and nothing later does, `COUNTED_AT_DECISION` in `src/metrics.rs`, and an `until` reads every other series.
A gauge is never on that list: a budget refills and a report comes with no request.
The harness refuses a cell that reads another series there, so a series new to the cells is sorted before it is read.

The step of an open send that is not held ends when the workers have counted its requests: the worker it names, or, for a send to the gateway, the workers together, which for pairs means the prefill workers together and the decode workers together.
So, but for held requests, no request of the script is on its way when a later step, or the script's end, reads a worker's count or the metrics page.
A worker counts a generation request when it arrives, and no other request: an open send on another route fails its step.
So does one whose requests the gateway holds back, since such a request reaches no worker: the step fails after ten seconds.
For a send to the gateway, the wait counts on each request reaching one worker, once: for a pair, one worker of each side.
A request that the gateway tried again at a second worker would be counted twice, and the step could end with another of its requests still on its way.
So the harness holds the gateway of such a cell to one attempt a request.
An open request that ends by itself with no answer at all, with a status that is no success and not listed in `ends`, or with its answer cut, fails the cell.
A stream is read as the event-stream format reads it: a line ends at a CR, a LF or both, and a line of no text ends an event.
A stream that stops inside an event, after any field of it, is cut too.
So is one on `/v1/chat/completions`, `/v1/completions` or `/generate` short of its `data: [DONE]` event, and one on `/v1/messages` short of `message_stop`.
So does one whose stream holds an event whose data is no JSON, other than `[DONE]`.
So does one whose stream holds an event that states an error, as the gateway ends the stream of a worker that failed.
Such an event's data, its `data:` lines joined, is JSON of the type `error`, or holds an `error` that is not null.
So is one that holds a choice whose `finish_reason` is `abort`, `error` or `failed`.
An event whose data is over 64 KiB fails its request too: the harness keeps no more of one.
When `ends` lists non-success outcomes (`status` in `100..600` outside `200..300`, and an optional non-empty `code`), an open request whose whole answer carries a listed status (and `error.code`, or `x-smg-error-code` when a JSON `error` object omits `code` as on `/v1/messages`, where named) ends cleanly there while the script goes on.
On a non-held open send to the gateway, listed endings without `x-smg-routed-worker-id` or `x-smg-preempted` are correlated against worker receipts: requests no worker received do not leave the step waiting for a worker count that cannot arrive, while requests a worker already counted (such as upstream `504` timeouts or gRPC worker errors) still wait for every remaining request of the send to be counted.
Such a send is refused for the request IDs that `attempts` refuses. It fails where an ended request cannot be matched to its receipts, such as by an ID that turns out ambiguous in the run: at once during the request's step, or when the run ends, after the last receipts are read, for a request that ended after its step.
On an EPD bed, `ends` on a non-held media send is not supported yet: a TokenSpeed prefill files its receipt before waiting for encode, so the wait cannot tell an aborted handoff from a counted prefill.
On a `held` send, the `until` behind it still waits for `smg_policy_admission_requests_total{result="held"}` to rise by all `count` requests (so a refusal given instead of a hold times it out), and `cancel: { after_ms: N }` with `N` shorter than arrival time leaves a step's count short too.
With `cancel: { after_ms: N }` (`N >= 1`), the client drops each request `N` ms after dispatch if it is still open; a failure before then still fails the cell.
With `cancel: { after_events: N }` (`N >= 1`), the client validates `N` non-terminal JSON events of the stream (leaving out `[DONE]` and `/v1/messages`'s `message_stop`) and drops the connection there, failing immediately if the route's terminal marker or EOF arrives short of `N` events.
Once a request cancels or ends by itself, later steps can wait on metrics and read them while the gateway stays up, and `ended_before` / `ended_after` reads when each request ended.
A cell reads the refusals it expects with a send that is not open.

**`wait`** pauses the script: `wait: { ms: 200 }`.

**`until`** pauses the script until a condition holds, and fails the cell when it does not hold in time.
The condition is one of `report_read`, a load report the gateway has read, `metric`, a series of a program's metrics page, and `ready`, a gateway that answers ready.

| Word | What it is | Unwritten |
|---|---|---|
| `report_read.worker` | The worker whose load report it is. | Required in a `report_read` |
| `report_read.running` | The requests the report counts as running. | Not asked |
| `report_read.waiting` | The requests the report counts as waiting in the worker's own queue. | Not asked |
| `report_read: every` | A report of every listed worker. Not supported yet. | |
| `overloaded` | How many workers are held overloaded. Not supported yet. | |
| `leader` | The controller replica that leads. Not supported yet. | |
| `answered` | `{ of, count }`: how many requests of a load have their answer. Not supported yet. | |
| `ended` | `{ of, count }`: how many requests of an open send have ended by themselves. Not supported yet. | |
| `metric` | A series, written as an entry `metric` of `expect` is: `{ name: smg_policy_admission_held, labels: { admission: gate }, is: 8 }`. | Not asked |
| `ready` | A gateway's name, or `each`: the gateway's `/readiness` answers 200. Under `each`, every gateway answers 200 in one round of reads. | Not asked |
| `aborts` | `{ worker, count }`: waits until the worker's `/admin/ops/all` reports an abort count matching `count` (a bound). | Not asked |
| `within_ms` | How long the script waits. | `10000` |

A `report_read` of one worker names `running`, `waiting` or both, and optional `of` for one gateway's name on a multi-gateway cell; it is refused under `controller` or with more than one gateway when `of` is omitted.
`gateway_reads`, its old name, is read as `report_read`.
An open request that fails while an `until` waits fails the step.

**`state_load`** makes a worker state a load in its reports from the step on, in the place of its own counts: `state_load: { worker: a, load: { num_waiting_reqs: 8 } }`.
The `load` is the body of the mock worker's `POST /admin/load/{name}`, which its README lists: a field it does not take refuses the cell.
The harness fills `{name}` with the name the worker's process goes by, which is not the cell's name of the worker.
A `rank` beside the `load`, the rank of a worker with data-parallel ranks, is not supported yet.

**`health`** makes a worker's health check answer as stated from the step on, over HTTP or gRPC: `health: { worker: b, serving: false }`.
With `serving: false` the mock worker answers its health check as not serving, and still serves every request it is sent; `serving: true` turns the check back.
The step ends once the worker's admin API has answered `POST /admin/serving/{port}`, `{port}` the worker's own port, and waits for no gateway.
An `until` of `smg_worker_state` (`{ state: excluded, reason: not_ready }` or `{ state: available, reason: none }` at 1) waits until the gateway's routing state has observed the transition, and with `of: each` until every gateway has: each probes on its own clock.
By its defaults a gateway probes a worker once a minute and reads it unhealthy at the third failed probe, well past an `until`'s ten seconds, so such a cell sets `--health-check-interval-secs` in `gateway.args`.
A worker that a `restart` or a `replace` starts again answers as serving, and a killed worker takes no `health` step until one of them starts it.
`health` under `controller` is not supported yet.

**`fault`** arms or clears a request fault hook on a realistic mock worker via `POST /admin/fault/{worker}/fail`: `fault: { worker: bad, status: 503, count: 1 }`.
Takes `worker` (required; must run with `--engine realistic` and be running), `status` (`0` alone to clear, `0` with positive `stall_ms` to stall and then serve, or `400..=599`), `count` (`>= 1`; omitted keeps the fault armed until cleared), `after_tokens` (cuts a stream after K tokens; needs `status` or `finish: error`; refused when positive on a `prefill` or `encode` worker, which has no output to cut and fails at once), `finish` (`error`), and `stall_ms` (positive when it is the only action).

**`join`** starts a worker declared `joins: later` and registers it (via `POST /workers` on every gateway, or via the controller's discovery manifest under `controller`), waiting until every gateway lists it as healthy (and ready over gRPC): `join: b`.
At least one worker must start at the start, every `joins: later` worker must be joined once, and no earlier step may reference it.

**`leave`** removes a worker (via `DELETE /workers/{id}` on every gateway, or from the controller's discovery manifest under `controller`) and waits until none lists it: `leave: b`.
The worker's process stays as it was so its received count stays readable.
A worker leaves once, and no later `until.report_read` may name it.
Refused when `gateways` is empty.

**`restart`** ends a running worker process (or starts a killed one again) on the same ports, preserving its earlier received count and receipts: `restart: a`.
If the worker is listed, the step waits until every gateway lists it as healthy (and ready over gRPC).
On the controller replica, `restart: lead` ends its process where one still runs, frozen or not, and starts a new one on the same ports.
The step waits until the new process answers ready, and no longer.
The new process keeps nothing of the one before, and answers `Busy` until its worker list is proven: [the controller bed](deployment.md#a-controller-that-fails) says what a script waits for.
Under `controller`, `restart: g1` ends a gateway process where one still runs (discarding its open requests after `SIGKILL`) and starts a fresh process on the same ports (same `$HOSTNAME-$port` identity), waiting until it lists every live worker as healthy.
Restarting a gateway without `controller` is not supported yet.

**`replace`** removes a listed worker, ends its process if running, starts a fresh process on the same ports, and registers it again, waiting until every gateway lists it as healthy under a new worker ID: `replace: a`.
Its earlier received count and receipts are preserved.
Under `controller`, `replace: g1` ends a gateway process where one still runs (discarding its open requests after `SIGKILL`) and starts a fresh process on new loopback ports (a new `$HOSTNAME-$port` identity), updating the gateway's URL and metrics address and waiting until it lists every live worker as healthy.
Replacing a gateway without `controller`, a controller replica, or a worker when `gateways` is empty is not supported yet.

**`kill`** ends a running worker process abruptly without removing it from the gateways, preserving its earlier received count and receipts: `kill: b`.
A killed worker cannot take direct sends (`send.to`), `state_load` or `health` until a later `restart` or `replace` starts it again.
On the controller replica, `kill: lead` ends its process abruptly, frozen or not: its gateways keep the worker list they had.
Under `controller`, `kill: g1` ends a running gateway process abruptly (discarding its open requests after `SIGKILL`); no send, metric read, readiness wait or worker membership step may target or depend on a stopped gateway, and the script must restart or replace it before ending.
Killing a gateway without `controller`, or `{ process, at }` at a lease point, is not supported yet.

**`pause`** freezes the controller replica's process, which keeps its state and its connections and answers nothing: `pause: lead`.
The step ends once the process stands stopped.
**`resume`** wakes it, and waits until it answers ready again: `resume: lead`.
Freezing a worker or a gateway is not supported yet.

A script ends with its controller running, since the rules read the controller's page then: a `restart` follows the last `kill`, and a `resume` or a `restart` the last `pause`.
While the controller is killed or frozen, no `until` reads its page.
Nor does a `join`, a `leave`, a `replace` or a worker's `restart` run then: no gateway learns of a worker's change until the controller runs.

**`spec`** replaces the gateway's watched `spec.yaml` with another file of the cell's folder, and waits for the gateway to take or refuse it: `spec: { file: spec-2.yaml }`.
`file` is a plain file name in the cell's folder (not `cell.yaml`), read when the cell loads, up to 128 KiB.
A step whose file matches the spec already in force (by bytes, or as YAML ignoring comments, key order, valid `generation` integers, empty optional top-level sections, and the `view.engines` alias for `view.runtimes`) is refused at load: the gateway neither applies nor refuses an unchanged spec.
Unwritten, `refused` is `false`: the step waits for `smg_policy_spec_generation` and `smg_policy_spec_apply_total{result="applied"}` to rise, and fails at once if `rejected` rises.
With `refused: true`, the step waits for `smg_policy_spec_apply_total{result="rejected"}` to rise while `smg_policy_spec_generation` and `applied` stay unchanged, and fails at once if either moves.
An open request that fails while the step waits fails the step.
The step fails too where the gateway has neither taken nor refused the file within ten seconds.
`spec` under `controller` or with more than one gateway is not supported yet.

**`mark`** names a point of the script, recorded when the step runs: `mark: start`.
A mark's name is small letters, digits and dashes, and no two marks share a name.
A header's `less_seconds_since` reads elapsed time from a mark that stands before its send.

**These steps are not supported yet.**

| Step | What it is |
|---|---|
| `reports` | `{ worker, muted }`: whether the worker sends load reports. |
| `load` | `{ as, rate }` and a send's `via`, `path`, `headers`, `prompt_tokens` and `body`: requests at `rate` a second, in the background. |
| `load_rate` | `{ of, rate }`: a load's new rate. |
| `end_load` | A load, by name: it stops, and its requests are answered. |
| `together` | A list of `send` steps that start at the same instant. |

## The entries of `expect`

Each entry is a map of one key: `answers`, `received`, `calls` or `metric`.
The key `peak`, the most requests each worker held at once, is not supported yet.
Nor are `under`, the cases that read the entry, and `why`, written beside the key.

**`answers`** holds the answers to one send.

| Word | What must hold |
|---|---|
| `of` | The send, by its `as` name. Required. |
| `status` | One status for every answer, or a map of a status to a count: `{ 200: 5, 429: 3 }`. A status the map leaves out is carried by no answer. Required. |
| `code` | The code in the body of every answer: `error.code`. |
| `param` | The parameter in the body of every answer: `error.param`. Refused as `null`. |
| `message` | The message in the body of every answer: `error.message`. Refused as `null`. |
| `headers` | A header of every answer: its value in quotes, or a map of `present`, `min` and `max`. |
| `worker` | How many of the answers each worker served, by the worker's name. |
| `one_worker` | `true`: one worker served every answer. |
| `in_turn` | `true`: the workers served the answers in the order sent, each once a round, the round repeated. `false`: every answer names a worker and the answers break that order. Refused for a send `at_once` or as `null`; `false` is also refused where no answer order can break the turns (fewer than three requests, a send `to` a worker, `one_worker: true`, or one worker). |
| `took_ms` | How long each answer took, in milliseconds. |
| `attempts` | How many mock-worker receipts each request left, matched by its `x-request-id` (or `body.rid` on gRPC workers): 0 for a refusal, 1 for a single send, 2 for a retry or a pair. A receipt counts for a request only when no other request could have caused it; another send's empty gRPC `body.rid` still owns the bare empty wire ID and the suffixed wire IDs SMG derives from it. Refused when checked request IDs (or gRPC `body.rid` values) repeat, overlap derived gRPC wire suffixes, cannot be verified unique above 4,096 requests, or carry an empty gRPC `body.rid`. Fails in the run where a request shares a receipt with another request (or shares an echoed ID), or where an answer has no receipt of its own while a receipt of the run matches no request (such as an HTTP receipt with an unreadable `x-request-id` and no `body.rid`). |
| `only` | A status: the entry reads the answers of that status alone, and its `status` names that one. So one send's refusals can carry a code and headers its other answers do not. Such an entry fails where no answer carries the status, and it does not count as the send's entry. |
| `stream` | `{ events, done, usage, error }`: requires `body.stream: true` on a modeled SSE route (`/v1/chat/completions`, `/v1/completions`, `/generate`, or `/v1/messages`, ignoring query/fragment); checks each completed `text/event-stream` answer's SSE framing, JSON payloads, frame order (nothing after the terminal marker; only the terminal marker after a top-level error; no choice frame after finish or usage frames; valid `/v1/messages` stage and content-block order), non-terminal event count (`events`), terminal marker (`done`: `[DONE]` or `message_stop`), usage frame (`usage`), and mid-stream error event (`error`). |
| `ended_before`, `ended_after` | A send, or `{ of, status }`: every answer ended before the first, or after the last, answer of that send. For an open send, a request still open at the script's end counts as ending after every answer recorded during the script. |
| `still_open` | How many requests of an open send stand open at the script's end. Not supported yet. |

A header's map may also hold `less_seconds_since`, a mark before the send that lowers `min` by the whole seconds (rounded up) elapsed from the mark to each answer's end. Requires `min`.

Every send whose answers are read has an entry, and every entry states `status`.
So no other rule passes answers whose status the cell did not name.
The worker of an answer is the one the gateway names in the answer's `x-smg-routed-worker-id` header.
For a pair that is the decode worker: `in_turn: false` reads the decode side alone, and `received` and `attempts` read both sides.
`worker` counts each side of a pair by the worker's name: a decode worker for the answers that name it, and a prefill worker for the answers whose request it received, by the receipts `attempts` counts.
A request counts once for a prefill worker, however often that worker received it.
`one_worker: true` holds of each side of a pair: one decode worker by that header, and one prefill worker alone receiving every request by those receipts.
A request with no prefill receipt, or a receipt from a second prefill worker, fails `one_worker: true`; repeated receipts from the same prefill worker still hold.
`in_turn: true` holds of each side of a pair: the decode workers by that header, and the prefill workers by each request's receipts, the ones `attempts` counts, in the order sent.
On an EPD bed (using the default TokenSpeed wire, where prefill awaits the encode room before answering), sequential sends record each request's `encodes` delta: `answers.worker` counts how many answers each `encode` worker served (counting each encoder once per answer; refused on `at_once` sends, behind a held send, or on non-`tokenspeed` `--grpc-wire`), and `in_turn: true` checks zero encodes on text sends and one alternating encoder per single-item media request (refused for multi-item media sends, behind a held send, or on non-`tokenspeed` `--grpc-wire`).
A request with no prefill receipt, or more than one, even two from the same worker, breaks the prefill workers' turns at its own place.
Those receipts are matched by request ID: `in_turn: true` on a pair is refused for the request IDs that `attempts` refuses.
It, `one_worker: true`, and a prefill worker's count fail in the run where a request shares a receipt with another request (or shares an echoed ID), or where an answer has no receipt of its own while a prefill worker's receipt matches no request.
An answer that names a prefill worker comes from a route that takes one worker and no pair, as `/v1/messages/count_tokens` does: `worker`, `one_worker`, and `in_turn` read it by that header alone, and read no receipt of it.
An answer that names none, as a refusal the gateway gives itself, counts for no worker but a prefill worker that received its request.
A request that got no answer at all fails the cell.

**`received`** holds each worker's own count of the requests the gateway sent it: `received: { idle: 20, busy: 0 }`.
The requests that the script sent to a worker itself are left out of the count, as far as the worker counted them.
A worker counts generation requests alone.
`since` and `until` beside the counts, marks between which the counts are read, are not supported yet.
Nor are `each`, the count of each worker alone, and `fleet`, the workers' count together.

**`calls`** holds each worker's mock-worker admin count (`calls.<method>` on `/admin/ops/all`) for one RPC or HTTP metadata method: `calls: { method: get_tokenizer, worker: { a: 1, b: 0 } }`. `method` is one of `get_loads`, `get_tokenizer`, `get_model_info`, `get_server_info`, `health`, `subscribe_kv_events`, `http_health`, `http_load`, `http_server_info` and `http_model_info`. Counts accumulate across `restart`, `replace` and `kill`, and unlike `received` nothing is subtracted: every caller (the controller and every gateway) counts.

**`metric`** holds one series of a program's metrics page, read when the script has ended.

| Word | What it is |
|---|---|
| `name` | The series' name. |
| `labels` | Labels a sample must carry. The samples that carry them all are added up. |
| `is`, `min`, `max` | The value itself, the least value, the greatest value. One of these or `rose` at least. |
| `of` | The gateway or controller replica whose page is read, or `each` gateway alone. Refused as `null`. Unwritten, the first gateway. |
| `since`, `until` | Marks (refused as `null`, and in `until` steps): the value is read at `until` (unwritten, the script's end), and `rose` from `since` (must stand before `until`). No mark reads a controller replica or gateway that is stopped or frozen. |
| `rose` | A value, or a map of `min` and `max` (refused as `null` or empty): how much the value rose from `since` to `until` (or the script's end). Requires `since`, and `since` requires `rose`; cannot span a `restart` or `replace` of the controller replica or gateway it reads. A series absent at `since` counts as 0; one absent at both reads rose by 0 when another sample of its metric name appears on either page. |

A label's value is the text written: `band: 0` and `le: 0.50` name the values `0` and `0.50`.
A label's value may also be `{ not: x }`, any value but `x`; that is not supported yet.

## Counts and placeholders

A count is one number, or a map of `min` and `max`: `20`, `{ min: 18 }`, `{ min: 1, max: 3 }`.
A map names one of the two at least, and so does a header's map of `present`, `min` and `max`: an expectation that holds of every answer is refused.
So is a count from none up, `{ min: 0 }`, of `worker`, of `received`, of `calls`, of `took_ms` and of `attempts`.
Among the statuses of a send it says that the status may be carried, and in `until` that a report was read.

A text may hold a placeholder:

| Placeholder | What fills it | Where |
|---|---|---|
| `${n}` | The request's number in its send, from 0. | A send's header values and the texts of its body |
| `${<worker>}` | The address the gateway knows that worker by. | The same, and a metric's label values |
