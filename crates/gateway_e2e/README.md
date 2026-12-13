# gateway-e2e

End-to-end cells for the policy spec.

A cell starts the real gateway binary in front of mock workers, sends it scripted traffic, and holds every answer against what the cell expects.
A cell is data: no cell is code.
It is a folder of two files:

| File | What it holds |
|---|---|
| `spec.yaml` | One small policy spec: the smallest that shows the case. |
| `cell.yaml` | The mock workers, the traffic script and the expected answers. |

The cells stand under [`cells/`](cells), grouped by the part of the spec they show.

The repository's `e2e_test/` suite is another thing: it checks the gateway's API answers against real engines.
These cells check what a policy spec makes the gateway do: which worker serves a request, what is refused, what waits.

## Run the cells

Build the three programs, then run every cell:

```sh
cargo build -p smg -p mock-worker -p gateway-e2e --bin smg --bin mock-worker --bin gateway-e2e
./target/debug/gateway-e2e run
```

```text
1 cell, 8 at once; the run folder: /tmp/gateway-e2e-1765252800-4242-512000000
ok   plans/single-least-load (1.3 s)
1 cell: 1 passed, 0 failed
```

`gateway-e2e` finds `smg` and `mock-worker` beside itself.
Name another binary with `--gateway-bin` or `--mock-worker-bin`.
A name with no folder is read in the folder the run starts in, and never on the search path.

| Command | What it does |
|---|---|
| `gateway-e2e run` | Runs every cell. |
| `gateway-e2e run plans/single-least-load` | Runs the cells named. |
| `gateway-e2e run --jobs 2 --out e2e-out` | Runs up to two cells at once, and keeps the run folder at `e2e-out`. |
| `gateway-e2e run --cells my-cells` | Runs the cells of another folder. The folder may be one cell itself. |
| `gateway-e2e list` | Lists the cells, each with what it shows. |

The exit code is 0 when every cell passed, 1 when a cell failed, and 2 when the run could not be made.

Each cell gets a gateway and mock workers of its own, on free loopback ports.
No program takes a proxy from the environment, nor a setting by which a gateway asks its callers for a key or a token.
Those are the gateway's own key, the tenants' keys, the control plane's keys, and the issuer, audience and key set of its tokens.
A gateway that took one would shut its worker list to the harness.
The harness follows no redirect: a cell reads the answer of the program it asked.

The suite checks every selected cell before creating any cell's run folder or replacing files from an earlier run.
A cell's run folder holds each program's log, the spec the gateway ran, and `seen.json` with every answer the cell read.
A run writes `seen.json` once its script has ended and the write succeeds.
A cell that failed before then leaves the spec's copy and the logs its programs had written.
A run writes over the files that an earlier run of the same cell left in the run folder, and removes nothing else there.

The harness runs on Unix only.
Every folder and file a run makes is open to its owner alone.
Without `--out`, the run makes a new run folder under the system's temporary folder, open to its owner alone, and removes it once every cell passed.
Where a cell failed, the run folder stays and the run's last line names it.
A run folder named with `--out` is never removed: name one to keep the logs of a passing run.
The first line names the run folder as the run writes to it, with every link on its path followed.
A link on that path that leads to nothing refuses the run: the folder such a path will name is not known yet.
The run folder stands apart from the cells folder: one that is the cells folder, lies inside it or holds it is refused.
A cell's run folder is the folder of its name in the run folder itself.
A run removes or writes files only in a cell's run folder that the harness owns: one it makes, one that stands empty, or one that holds the marker file `.gateway-e2e-run` of an earlier run.
Any other folder there is refused before a file in it is touched, whatever path leads to it: name an empty folder, or one an earlier run made.
No cell runs where a link stands on that path of a cell the run names: its files would land somewhere else.
That holds whether the link leads to a folder or to none yet.
Nor does a cell run where a cell's file, or a link on the way to it, stands in the run folder.
Such a way holds a link: on the cell's folder, on its cell file or spec, or on what one of them leads to.
A run removes its earlier files in the run folder, so it would remove that file, or that link.
Every cell of the cells folder is read for this before the first one runs, whichever cells the run names.
A folder is known there by what it is on the file system, not by the spelling of its path.
Each named cell's run folder is made before the first cell runs.
Two cells that have one folder there refuse the run: a file system that folds case holds two such names for one.
A path that these checks cannot read refuses the run as well: a read that fails is not taken for a pass.
A run that is refused so ends with exit code 2, and so does a run with a name that no cell carries.

## A failed cell

A cell that fails prints one line for each expectation that did not hold.
This is a copy of the first cell that expects the wrong worker:

```text
FAIL plans/single-least-load (1.3 s)
     - `burst`: `busy` served 0 of the 20 answers, where the cell expects 20 (by worker: idle 20)
     - `busy` says it received 0 requests of the gateway, where the cell expects 20
     - `idle` says it received 20 requests of the gateway, where the cell expects 0
     its logs and what it saw: /tmp/gateway-e2e-1765252800-4242/plans/single-least-load
1 cell: 0 passed, 1 failed
```

## Write a cell

Make a folder under `cells/`, with a `spec.yaml` and a `cell.yaml`.
This is the cell `plans/single-least-load`, shortened:

```yaml
shows: Under a least-load profile the gateway sends each request to the worker that reports the shorter queue.

workers:
  - name: idle
  - name: busy
    args: [--engine, realistic, --timing, linear, --max-running, "1", --decode-base-ms, "10000"]

script:
  - send: { as: backlog, to: busy, count: 6, prompt_tokens: 16000, open: true }
  - until:
      report_read: { worker: busy, running: 1, waiting: 5 }
  - send: { as: burst, count: 20 }

expect:
  - answers:
      of: burst
      status: 200
      worker: { idle: 20 }
  - received: { idle: 20, busy: 0 }
  - metric:
      name: smg_worker_requests_total
      labels: { worker: "${idle}" }
      is: 20
```

A cell file that holds a word the format does not have, or a name that nothing defines, is refused before any program starts.
The format has words the harness cannot run yet: the tables below mark each one "Not supported yet".
A cell that writes one is refused before any program starts, by the word's name.
One written as `null` is refused too.

Names in `answers.headers` ignore ASCII case. Names in `metric.labels` are case-sensitive.
A cell that repeats a name in either map is refused.
So is a cell file over 128 KiB; a spec over 128 KiB, the gateway's own bound, is refused before the copy in its run folder is replaced.

### The top of the file

| Word | What it is |
|---|---|
| `shows` | What the cell shows, in one sentence. |
| `gateway.args` | Words added to the gateway's command line. |
| `workers` | The mock workers, each a process of its own that speaks HTTP. |
| `workers[].name` | The cell's own name of the worker: small letters, digits and dashes. No worker is named `n`, which is the placeholder of a request's number. Nor is one named `since`, `until`, `each` or `fleet`, the words a map of counts by worker holds beside the names. |
| `workers[].args` | Words added to that mock worker's command line: how the worker behaves. The mock worker's README lists them. A flag of an address, a port or a count of listeners is the harness's and refused. |
| `workers[].wire` | `http` or `grpc`: the wire the worker speaks. Not supported yet. |
| `workers[].role` | `single`, `prefill`, `decode` or `encode`: the part of a request the worker serves. Unwritten, `single`. Not supported yet. |
| `workers[].ranks` | The worker's data-parallel ranks, 2 and up. Not supported yet. |
| `workers[].provider` | `openai`: the worker is registered as an external provider. Not supported yet. |
| `workers[].joins` | `at-start` or `later`: `later` starts and registers the worker at a `join` step. Not supported yet. |
| `controller.replicas` | The names of the controller's replicas, the first one leading at the start. Not supported yet. |
| `controller.copies` | `false`: the standbys copy nothing of the leader. Unwritten, they do. Not supported yet. |
| `controller.dial` | The replica the gateways dial. Unwritten, the last one. Not supported yet. |
| `gateways` | The gateways' names. Not supported yet. |
| `not_under` | Cases the cell is not run in: each names values of `mode`, `wire` and `gateways`, and a `why`. Not supported yet. |
| `script` | The traffic, step by step. |
| `expect` | The expected answers. |

The harness starts the gateway with the cell's spec and the workers' addresses.
It also asks the gateway to name the worker of each answer in a header, and to read the workers' load reports every 100 ms.
For a cell that leaves requests to the gateway open, it also holds the gateway to one attempt a request, with `--retry-max-retries 1`: such a cell cannot read what a gateway does at a second try.
With no retry, the gateway streams each request's body to the worker unread, where it reads the body whole otherwise.
A cell holds which path it takes with the metric `smg_router_request_body_path_total` and its label `path`.
That cell names no `--retry-max-retries` of its own, or it is refused when it is read: the gateway takes no command line that holds the word twice.
Every other cell's gateway retries as the gateway's defaults and the cell's own words say, and a worker then counts each try.
A cell cannot turn the gateway's own key on yet.
The harness reads the gateway's worker list with no credential, so such a gateway would never read as up.

### The steps of `script`

Each step is a map of one key: `send`, `wait`, `until` or `state_load`, or one of the keys of the last table of this section, which are not supported yet.

**`send`** sends requests.

| Word | What it is | Unwritten |
|---|---|---|
| `as` | The name the expected answers call these requests by. | Required |
| `to` | A worker's name: the requests go to that worker itself, past the gateway. | The gateway |
| `count` | How many requests. | `1` |
| `at_once` | `true`: the requests leave together. The requests of an open send always leave together. | Each leaves when the one before it was answered. |
| `open` | `true`: the requests stay open, and no answer is read. The script goes on when the workers have counted them. | The script waits for every answer. |
| `held` | `true`, on an open send to the gateway: the gateway holds the requests. The next step is an `until` of a metric that waits for them, or the cell is refused. | The step waits for the workers' count. |
| `path` | The route. It begins with `/`. | `/v1/chat/completions` |
| `headers` | Headers of each request. | None |
| `prompt_tokens` | The prompt's size in tokens, for the chat the harness writes. | A prompt of one word |
| `body` | The body of each request. A `null` that is written is sent as `null`. | A short chat for the model `mock-model` |
| `via` | The gateway the requests go to, by name. Not supported yet. | |
| `cancel` | `{ after_ms }` or `{ after_events }`: when the client drops each request. Not supported yet. | |
| `ends` | A list of `{ status, code }`: outcomes with which an open request may end by itself. Not supported yet. | |

`at_once` may also be a number, the most requests in flight at once; that is not supported yet.

A send states `body` or `prompt_tokens`, not both.

A held request reaches a worker when the gateway lets it, at any later step.
So the `until` behind a held send first waits for the count of requests held, `smg_policy_admission_requests_total{result="held"}` over every admission, to rise by the send's requests since before the send.
It then waits for the value it names, read on pages scraped after that rise: the gateway writes the held gauge before the counts, so the page that shows the rise may show no queue yet.
That count only rises, so a request that leaves the hold as another comes does not hide the new one.
And nothing behind a held send reads a worker's count: an open send that is not held, a send to a worker itself, and a `received` entry are refused there.
A request is decided and placed before its answer and before a worker counts it, so the script's end orders what `expect` reads, except for a held request.
A held request can be placed after the script's end, and its placement moves the body path, the pick, the send to a worker, a ticket's end and the held gauge.
So behind a held send, `expect` reads only the counters a decision moves and nothing later does, `COUNTED_AT_DECISION` in `src/metrics.rs`, and an `until` reads every other series.
A gauge is never on that list: a budget refills and a report ages with no request.
The harness refuses a cell that reads another series there, so a series new to the cells is sorted before it is read.

A cell whose admission has a load limit starts with one request, in a band that no count of the cell reads.
The engine enters a worker in a load limit's pool at a request's first ask, from the load report it has kept by then, which can be none (#11676).
The load report the gateway shows can reach the engine later, so a wait on `report_read` does not tell that the limit counts the worker.
After that request the cell waits for `smg_policy_admission_load_limit_workers` at 1, the workers the engine counts, and `smg_policy_admission_load_limit_use_ratio` at 0, its use.
Once #11676 is fixed, the cells drop that first request.

The step of an open send that is not held ends when the workers have counted its requests: the worker it names, or, for a send to the gateway, the workers together.
So, but for held requests, no request of the script is on its way when a later step, or the script's end, reads a worker's count or the metrics page.
A worker counts a generation request when it arrives, and no other request: an open send on another route fails its step.
So does one whose requests the gateway holds back, since such a request reaches no worker: the step fails after ten seconds.
For a send to the gateway, the wait counts on each request reaching one worker, once.
A request that the gateway tried again at a second worker would be counted twice, and the step could end with another of its requests still on its way.
So the harness holds the gateway of such a cell to one attempt a request.
An open request that ends by itself with no answer at all, with a status that is no success, or with its answer cut, fails the cell.
A stream is read as the event-stream format reads it: a line ends at a CR, a LF or both, and a line of no text ends an event.
A stream that stops inside an event, after any field of it, is cut too.
So is one on `/v1/chat/completions`, `/v1/completions` or `/generate` short of its `data: [DONE]` event, and one on `/v1/messages` short of `message_stop`.
So does one whose stream holds an event whose data is no JSON, other than `[DONE]`.
So does one whose stream holds an event that states an error, as the gateway ends the stream of a worker that failed.
Such an event's data, its `data:` lines joined, is JSON of the type `error`, or holds an `error` that is not null.
So is one that holds a choice whose `finish_reason` is `error`.
An event whose data is over 64 KiB fails its request too: the harness keeps no more of one.
A cell reads the refusals it expects with a send that is not open.

**`wait`** pauses the script: `wait: { ms: 200 }`.

**`until`** pauses the script until a condition holds, and fails the cell when it does not hold in time.
The condition is one of `report_read`, a load report the gateway has read, and `metric`, a series of the gateway's metrics page.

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
| `within_ms` | How long the script waits. | `10000` |

A `report_read` of one worker names `running`, `waiting` or both.
`gateway_reads`, its old name, is read as `report_read`.
An open request that fails while an `until` waits fails the step.

**`state_load`** makes a worker state a load in its reports from the step on, in the place of its own counts: `state_load: { worker: a, load: { num_waiting_reqs: 8 } }`.
The `load` is the body of the mock worker's `POST /admin/load/{name}`, which its README lists: a field it does not take refuses the cell.
The harness fills `{name}` with the name the worker's process goes by, which is not the cell's name of the worker.
A `rank` beside the `load`, the rank of a worker with data-parallel ranks, is not supported yet.

**These steps are not supported yet.**

| Step | What it is |
|---|---|
| `mark` | A name: a point of the script that the expected answers read from or to. |
| `join` | A worker declared `joins: later`, started and registered. |
| `leave` | A worker taken off the gateway's list. Its process keeps running. |
| `restart` | A process, by name, ended and started again on the same ports. |
| `pause`, `resume` | A process, by name, stopped and let go on. |
| `kill` | A process, by name, or `{ process, at }` with `at` `after-renewal` or `before-renewal` for a controller replica. |
| `health` | `{ worker, serving }`: the worker's health route answers as stated. |
| `reports` | `{ worker, muted }`: whether the worker sends load reports. |
| `spec` | `{ file, refused }`: the policy spec replaced by another file of the cell's folder. |
| `load` | `{ as, rate }` and a send's `via`, `path`, `headers`, `prompt_tokens` and `body`: requests at `rate` a second, in the background. |
| `load_rate` | `{ of, rate }`: a load's new rate. |
| `end_load` | A load, by name: it stops, and its requests are answered. |
| `together` | A list of `send` steps that start at the same instant. |

### The entries of `expect`

Each entry is a map of one key: `answers`, `received` or `metric`.
The key `peak`, the most requests each worker held at once, is not supported yet.
Nor are `under`, the cases that read the entry, and `why`, written beside the key.

**`answers`** holds the answers to one send.

| Word | What must hold |
|---|---|
| `of` | The send, by its `as` name. Required. |
| `status` | One status for every answer, or a map of a status to a count: `{ 200: 5, 429: 3 }`. A status the map leaves out is carried by no answer. Required. |
| `code` | The code in the body of every answer: `error.code`. |
| `headers` | A header of every answer: its value in quotes, or a map of `present`, `min` and `max`. |
| `worker` | How many of the answers each worker served, by the worker's name. |
| `one_worker` | `true`: one worker served every answer. |
| `in_turn` | `true`: the workers served the answers in the order sent, each once a round, the round repeated. Refused for a send `at_once`. |
| `took_ms` | How long each answer took, in milliseconds. |
| `only` | A status: the entry reads the answers of that status alone, and its `status` names that one. So one send's refusals can carry a code and headers its other answers do not. Such an entry fails where no answer carries the status, and it does not count as the send's entry. |
| `stream` | `{ events, done, error }`: what the client read of each streamed answer. Not supported yet. |
| `ended_before`, `ended_after` | A send, or `{ of, status }`: every answer ended before the first, or after the last, answer of that send. Not supported yet. |
| `still_open` | How many requests of an open send stand open at the script's end. Not supported yet. |

A header's map may also hold `less_seconds_since`, a mark that lowers `min` by the seconds since it; that is not supported yet.

Every send whose answers are read has an entry, and every entry states `status`.
So no other rule passes answers whose status the cell did not name.
The worker of an answer is the one the gateway names in the answer's `x-smg-routed-worker-id` header.
An answer that names none, as a refusal the gateway gives itself, counts for no worker.
A request that got no answer at all fails the cell.

**`received`** holds each worker's own count of the requests the gateway sent it: `received: { idle: 20, busy: 0 }`.
The requests that the script sent to a worker itself are left out of the count, as far as the worker counted them.
A worker counts generation requests alone.
`since` and `until` beside the counts, marks between which the counts are read, are not supported yet.
Nor are `each`, the count of each worker alone, and `fleet`, the workers' count together.

**`metric`** holds one series of the gateway's metrics page, read when the script has ended.

| Word | What it is |
|---|---|
| `name` | The series' name. |
| `labels` | Labels a sample must carry. The samples that carry them all are added up. |
| `is`, `min`, `max` | The value itself, the least value, the greatest value. One at least. |
| `of` | The program whose page is read, or `each` gateway alone. Not supported yet. |
| `since`, `until` | Marks: the value is read at `until`, and a rise from `since`. Not supported yet. |
| `rose` | A count, or a map of `min` and `max`: how much the value rose between the marks. Not supported yet. |

A label's value is the text written: `band: 0` and `le: 0.50` name the values `0` and `0.50`.
A label's value may also be `{ not: x }`, any value but `x`; that is not supported yet.

### Counts and placeholders

A count is one number, or a map of `min` and `max`: `20`, `{ min: 18 }`, `{ min: 1, max: 3 }`.
A map names one of the two at least, and so does a header's map of `present`, `min` and `max`: an expectation that holds of every answer is refused.
So is a count from none up, `{ min: 0 }`, of `worker`, of `received` and of `took_ms`.
Among the statuses of a send it says that the status may be carried, and in `until` that a report was read.

A text may hold a placeholder:

| Placeholder | What fills it | Where |
|---|---|---|
| `${n}` | The request's number in its send, from 0. | A send's header values and the texts of its body |
| `${<worker>}` | The address the gateway knows that worker by. | The same, and a metric's label values |

## What is not here yet

- A worker speaks HTTP. The gRPC wires follow.
- A cell runs one gateway alone. Gateways under a controller follow.
- A cell uses one plan: a request that one worker answers alone. Pairs follow.
- No check yet holds the cells against the spec's schema, word by word.
