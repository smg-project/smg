# Hold low-priority requests under pressure

This page is for an operator whose batch work and interactive work share the same workers.
Batch requests can fill those workers, and interactive requests then wait behind them.
A *hold* makes low-priority requests wait while the workers are busy, and sends them on once one has capacity again.

In a policy spec, a hold is written in an *admission*: a named block that a binding points to.
A *binding* is the spec's rule that says which requests use which *profile*, and a profile is one way to choose a worker.
Read [How a decision works](how-a-decision-works.md) first, and [Write a policy spec](write-a-spec.md) for the shape of a spec.
An admission can also set rate limits: [Rate limit tenants](rate-limit-tenants.md) covers those.

## What a hold does

1. A spec lists its admissions by name, and a binding points to one.
2. Each request has a [priority band](policy-spec.md#tenants), its number after its tenant's cap.
   Bands up to the highest queue priority may wait, or every band if the top queue states none.
3. A request in any other band is never held: it is *placed*, which means that a worker is chosen for it, as before.
4. The admission measures each worker with up to six *load limits* across all roles.
   A worker is *overloaded* if any of its limits closes.
5. The queue checks only limits that count sends.
   A request can pass when each required pool has a worker under those limits and no request for its model waits ahead.
6. Otherwise the gateway holds the request, and sends its client nothing yet.
7. The queue with the higher priority goes first, then the earlier arrival under `fifo`, the default.
   Once the first held request of a queue has waited the queue's `starvation_threshold_ms`, it goes ahead of that order.
8. When a worker has capacity again, the first held request is placed like any other.
   Under `order: first-fit`, if the first request does not fit that worker, the earliest requests in its queue that fit go ahead.
   Under `order: smallest-first`, that queue's smallest requests go first.
9. A request that waits past its longest wait is refused, and so is a new one that finds the hold full.
10. At a shutdown, the gateway refuses every request that it still holds.
11. Each queue keeps its own longest wait and cap, as [Which requests it holds](#which-requests-it-holds) explains.

## A worked example

This spec holds the bands below 0 while every worker has four requests, queued or just sent:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

| Field | Here | What it does |
|---|---|---|
| `load_limits` | one load limit of the `single` role | Up to six across all roles. See [Load limits](#load-limits). |
| `scheduler` | its three words | Its mode, `Retry-After` and queues. Optional: omit it to steer placement without holding requests. |
| `mode` | `enforce` | Holds requests; `count-only`, the default, only checks and counts. |
| `retry_after_s` | 10 to 30 | The range of seconds that a refusal's `Retry-After` is drawn from; each end is from 1 to 65535. |
| `queues` | one queue | The scheduler lists one to eight queues. |
| a queue's `priority` | -1 | Here the queue holds every priority below 0. A top queue that leaves it out takes every priority above the others. |
| a queue's `size` | 500 | The most requests the queue holds at once, from 1 to 65535. |
| a queue's `timeout_ms` | 60000 | The longest a request waits in the queue, from 1 to 3599999 milliseconds. |

A scheduler must state `retry_after_s` and `queues`, and each queue its `size` and `timeout_ms`.
One queue may omit `priority` to take every priority above the other queues.
Every queue `order` is optional, and none requires `starvation_threshold_ms`.

The binding switches the admission on by naming it.
An admission that no binding names is off: it checks and counts nothing.
This spec writes only the words that it needs: [Load limits](#load-limits) lists a load limit's other words, and [Admissions](policy-spec.md#admissions) shows the block with every word.

A spec from an earlier release may write words that left this block: it is refused at the first of them, one word at a time.
[The field reference](spec-field-reference.md#the-six-words-of-the-old-layout) says where each went.
An admission that wrote no `priority` then held the bands below 0 alone, so its queue writes `priority: -1`, as the queue above does.

The load limit adds two values for each worker: its queued requests, `load.queued`, and the requests sent to it since its last load report that have not ended, `sent.requests`.
A worker's latest load record counts at any age.

gRPC workers push load records to the gateway or its [controller](#where-it-runs) over `SubscribeKvEvents`.
The gateway or controller polls HTTP workers every 10 seconds by default.
Set its HTTP interval with `--load-monitor-interval` in seconds or `--load-monitor-interval-ms` in milliseconds.

The engine reads a worker again at each of its load reports, and once a second in between.
So a held request's turn can come up to a second after the end that freed a worker for it.
Each model's held requests then get their turns in order, one for each worker with capacity: under a controller, at all its gateways.
A queue can change that order: [Which requests it holds](#which-requests-it-holds) says how.
A `load.` figure still counts work that ended: that capacity comes back all at once, at the worker's next report.

Under this spec a client can lower a batch request to band -100 with `x-smg-priority: bulk`.

Suppose two workers report 3 and 4 queued requests and each has a limit of 4.
The filter `not-overloaded` leaves only the first worker, so it gets the first `bulk` request.
Both workers now have a load of 4, so the next `bulk` request waits.
A request without the header skips the queue but still uses the filter.

By default a worker regains capacity at 90 percent of its ceiling, here 3.6.
The load counts whole requests, so a worker can take the waiting request when its load falls to 3.
A new report or the end of a sent request can bring it there.
[Load limits](#load-limits) explains `reopen_at_percent`.

An SMG gateway runs this spec: start it with `--grand-central on --policy-spec FILE`, and leave `--priority-scheduler-enabled` off.
[Run Grand Central inside the gateway](run-in-the-gateway.md) has the flags, and [Try it in five minutes](try-it.md) shows a start over two mock workers.

The spec takes the place of the gateway's routing flags, and the start refuses each of them beside it.
To keep the routing that you run now, start from the spec that your flags mean: `--print-policy-spec` prints it.
Extend the printed admissions or add an `admissions` block if there is none.
Name the admission on each binding whose requests may wait.

## Keep each worker under its size

The filter `has-capacity` uses the admission's limits for each worker.
Use `has-room` for an extra preference, such as leaving room for the next request.
This spec adds one to the worked example's profile, with the same metrics as the load limit, in the filter's own words `used` and `capacity_per_worker`:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter:
      - healthy
      - not-overloaded
      - has-room:
          used: { load.queued: 1, sent.requests: 1 }
          capacity_per_worker: 3
      - not-tried
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

`has-room` keeps a worker whose use is at most the filter's capacity, and the request then adds one.
So the filter's capacity here is 3, one under the load limit's 4.
The filter is soft: where no worker has room, it keeps every worker, and only the load limit holds a request.
It reads the sends already made, so two requests decided at the same moment can still choose the same worker.
[Keep workers from overfilling](route-by-load.md#keep-workers-from-overfilling) has the filter's rule.

## Where it runs

An admission's `scheduler` has two modes.
Under `count-only`, the default, it checks each request and counts what it would hold, and holds nothing.
Under `enforce` it holds.

| Program | `count-only` | `enforce` |
|---|---|---|
| An SMG gateway alone | Yes. | Yes, with the gateway's priority scheduler off. |
| SMG gateways that ask a controller | Yes. | Yes, with each gateway's priority scheduler off. |
| A program that links the library | Yes. | Yes, where it keeps a held request until its turn (`holding_requests`). |

A cap under `"*"` alone needs no tenant declaration from the host.

A queue's `can_preempt` acts under `enforce`, in a program that also waits for the word that puts a placed request out.
An SMG gateway waits for it, alone and under a controller.
A program that links the library waits for it where it places through `InProcess::preemptible`.
It also tells the engine each answer's first byte, and stops a request that is put out at its worker.

The *controller* is the standalone Grand Central service that several gateways ask: [Run the service](service.md) covers it.
Under a controller, the controller keeps the hold: one order and one cap for all its gateways.
Each gateway keeps its held requests open, and asks the controller again when the controller says that a request's turn has come.

A hold stands under each plan.
A binding's *plan* says which roles of worker one decision covers: [Prefill-decode and encode](prefill-decode-and-encode.md) explains the three plans.
The `epd` plan covers a prefill-decode pair and *encode* workers, which serve a request's images and other media.

A gateway whose priority scheduler is on (`--priority-scheduler-enabled`) refuses `enforce`: the priority scheduler already makes requests wait by class.
It refuses at its start, and it refuses a spec with `enforce` that a controller pushes.
The priority scheduler is the gateway's own, set by its flags; this page's plain *scheduler* is always an admission's `scheduler` block.

## Which requests it holds

A queue takes a request by its priority after the [tenant's cap](policy-spec.md#tenants).
The policy spec can name its own priority header and values, and a tenant can have a priority of its own.
With the default table and no written cap, a caller can mark work down to `bulk`, while `interactive` and `system` both reach band 0.

A queue holds its own `priority` and every lower number above the next queue's priority.
The lowest queue holds every number below its own.

A lone queue with `priority: -1` holds every band below 0: `bulk`, and an unmarked request whose tenant's `priority` puts it there.
A queue that takes priority 0 holds unmarked requests at the table's default of 0 too.
A queue that leaves `priority` out is the top queue: it takes every band above the other queues, and every band where it stands alone.
One queue at most leaves it out.
A request whose band no queue takes is never held.

A scheduler lists one to eight queues, each with its own `size` and `timeout_ms` for its cap and longest wait.
No two queues may state the same priority.
Every whole number is a band, so a scheduler that holds band 100 and band -100 holds each band between them too, in one of its queues.
A request of a queue at its `size` is refused as at a full hold, while the other queues' requests are still held.

Here `interactive` has a queue for 100 alone, and `bulk` has one for -100 and below.
The queue at 99 holds priorities -99 through 99.

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
tenants: { "*": { max_priority: 100 } }
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: 100
          size: 100
          timeout_ms: 10000
        - priority: 99
          size: 300
          timeout_ms: 60000
        - priority: -100
          size: 100
          timeout_ms: 600000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

The cap of 100 lets callers reach the `interactive` queue.
When the workers are busy, an unmarked gateway request waits in the middle queue at 0 and a `system` request in the first at 100.
With a cap of 200 for its tenant, a `system` request would pass all three queues.

The example leaves out the scheduler's `size`, the load limit's `headroom_percent` and `reopen_at_percent` and each queue's `order` and `can_preempt`: they keep their defaults.
It leaves out each queue's `starvation_threshold_ms` and `limit_percent` too, so no queue ages and each reads every load limit whole.

The scheduler's own `size` bounds every queue together.
Left out, that cap is the sum of the queues' sizes.

A queue can also state `starvation_threshold_ms`: the age at which its first waiting request is starved.
Where a worker has capacity again, a starved request goes ahead of every higher band, and ahead of a request that arrives.
A queue that states no threshold does not age.

A queue's `order` says which of its waiting requests goes next: `fifo`, the default, or `first-fit`, `best-fit`, `smallest-first` or `tenant-fair`.
A held request keeps its size.
Until it starves, `first-fit` and `best-fit` require one worker in each role to have room for it under all that role's limits.
The queue checks the workers' current loads at each turn.

Under `first-fit`, the earliest of the queue's first 32 requests that fits goes, then the next.
Under `best-fit`, the request among those 32 that fits and leaves the least room on the tightest limit goes next.

Under `smallest-first`, the smallest of the queue's 32 smallest that fits goes, then the next, while room lasts.
A request's size is its tokens left to prefill where a load limit of the admission reads them, and else its prompt's tokens.
Where none of those 32 fits, the queue's earliest request goes if it fits, as under every order.

Under `tenant-fair` the queue's tenants take turns.
The next tenant whose earliest request fits goes, and requests of no tenant take turns as one.

Under `first-fit`, `best-fit` and `tenant-fair`, no request passes one that has waited half of the queue's `timeout_ms`, rounded up to a whole millisecond.
Under `smallest-first`, once the queue's earliest request reaches `starvation_threshold_ms` or half of `timeout_ms`, it goes first and up to 3 smaller requests may interleave before the next arrival-order turn.
No request of a lower queue passes this way, and `starvation_threshold_ms` still promotes ahead of higher bands.
A request that arrives takes its place behind the waiting requests in its queue, and the order may then choose it.
[Admissions](policy-spec.md#admissions) has a queue's fields and rules.

This admission holds band 0 too, and gives the bands below 0 a longer wait and a cap of their own:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      size: 500
      queues:
        - priority: 0
          size: 500
          timeout_ms: 60000
        - priority: -1
          size: 100
          timeout_ms: 600000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

A request of a band below 0, such as `bulk`, waits ten minutes at most there, and the hold keeps 100 of them at most.
Here an unmarked gateway request is in band 0 and waits at most a minute, the first queue's `timeout_ms`.
This spec writes no `max_priority`, so requests marked `interactive` or `system` also reach band 0 and may wait in the first queue.
The scheduler's `size`, 500, bounds both queues together.

This example leaves out the load limit's `headroom_percent` and `reopen_at_percent` and each queue's `order` and `can_preempt`: they keep their defaults.
It leaves out each queue's `starvation_threshold_ms` and `limit_percent` too, so neither queue ages and both read every load limit whole.

A queue may also state `limit_percent`: the percent of each worker's ceiling under which a request of its bands passes.
With a ceiling of 10 and `limit_percent: 80`, a request of that queue waits once every worker carries 8.
A queue above it that leaves the word out passes its requests up to 10.
No queue states more than the queue above it, so what a queue leaves over its part stays free for the bands above.
A starved request is the exception: it is judged by each worker's whole ceiling.

A queue may also say `can_preempt: true`.
A request of its bands that would wait then puts out one placed request of a lower queue, as far as that queue's `preemptible` reaches.
A queue's `preemptible` is `never` where it writes none, and nobody puts its requests out.
Under `before_first_byte` a request is put out while it has sent no data frame of its answer, and under `always` at any time.

The engine puts a request back where it is put out before its first data frame.
Its host's wait ends with a ticket, first among the waiting requests of its queue.
A program that links the library takes that ticket, and places the request again at its turn.
An SMG gateway takes no such ticket yet: [What the client sees](#what-the-client-sees) has its answer.

Only a request whose host waits for that word can be put out.
An SMG gateway waits for it, alone and under a controller, until the first data frame of a request's answer: [What the client sees](#what-the-client-sees) has its answer.
So it reads a queue's `always` as `before_first_byte`.
No test of the gateway runs it under a controller yet: [What works where](what-works-where.md) lists where each feature runs.

Some requests are never put out there.
One is a request past its first placement: a tool loop behind its first model call, or a request that the gateway places again on another worker.
The others are a realtime call, socket or set-up, a `/v1/responses` request with `background: true`, and a streamed one that runs tools.
A stream whose first event does not wait for its worker, such as a `/v1/messages` stream, is not put out behind that event.
A streamed prefill-decode request to HTTP workers is put out no more once both workers have answered.

Under a controller such a request can still be chosen to be put out: the controller does not hear which requests its gateway waits for.
Nobody is put out then, and the request that chose it waits on.

Two rules bind the word, and the validator checks the first.
A queue under it writes `preemptible: before_first_byte` or `always`: where none does, `true` is refused.
The scheduler's `mode` is `enforce`: under `count-only` every request is placed, and nobody is put out.

A request puts one request out, and only where it is the next of its queue to go.
Among 32 looked at, the one put out is a request that has sent nothing, then the lowest queue's, then the one placed last.
Inside a queue the priority number plays no part.
A request that waited its queue's `starvation_threshold_ms`, and so took its turn starved, is never put out.

A request that is put back waits first among the waiting requests of its queue.
It keeps its queue's `timeout_ms` under the spec in force, less what it waited on a ticket before.
No ticket of its queue passes it, it is filed over either cap, and it is not put out again.
Under `always` a request put out behind its first byte ends: its host ends the stream with an error.
Under a controller a queue's `never` holds, its `always` reads as `before_first_byte`, and no request is put back.

This admission gives its upper queue `can_preempt` among its words, and its lower queue `preemptible`:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
tenants: { "*": { max_priority: 100 } }
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: 100
          size: 300
          timeout_ms: 30000
          starvation_threshold_ms: 10000
          order: first-fit
          can_preempt: true
        - priority: -1
          size: 100
          timeout_ms: 600000
          limit_percent: 80
          preemptible: before_first_byte
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

The cap of 100 lets an `interactive` request reach band 100 in the queue that can put a lower band out.

| Field | Here | What it does |
|---|---|---|
| a queue's `limit_percent` | 80 | A request of the lower queue passes while a worker's load is under four fifths of its ceiling. A fifth stays free for the bands above. |
| a queue's `starvation_threshold_ms` | 10000 | A request that has waited ten seconds is starved: it is tried ahead of every higher band. |
| a queue's `order` | `first-fit` | Where the first waiting request does not fit one worker's remaining capacity, the earliest of the queue's first 32 that fits goes. |
| a queue's `can_preempt` | `true` | A request of bands 0 to 100 that would wait puts out one placed request of a band below 0. |
| a queue's `preemptible` | `before_first_byte` | A placed request of a band below 0 can be put out until its first byte. |

The first queue holds bands 0 to 100, and the second every band below 0.
So a request of the first may put out a placed request of the second.

This example leaves out the scheduler's `size` and the load limit's `headroom_percent` and `reopen_at_percent`: they keep their defaults.
Its upper queue leaves out `limit_percent`, and its lower queue `starvation_threshold_ms`, `order` and `can_preempt`: they keep their defaults.

The room that a request leaves when it is put out is not kept for the request that put it out.
That request waits in its queue as any held request does, and the room goes to the first request that waits then.

That room can come late, or not at all:

- Under a load limit that reads a `load.` name, the worker's last load report can still count the request that was put out.
  The room then comes behind that worker's next report: one report interval and a second at the most.
- So give a queue that says `can_preempt` beside such a load limit a `timeout_ms` over the report interval and a second.
  A request of a shorter wait gives up before the room comes, though it put a request out.
- A request that gives up and asks again before the room came can put a second request out.
- A `sent.` name beside the `load.` name lets the room of a request sent after the worker's last report come at once.
- A load report can also cross the request: measured before its send, and received after its end.
  The send then stays counted until that worker's next report, under any load limit.
  A worker that reports no more holds the room for as long as the load limit counts it.
- Under load limits of `sent.` names alone, a load report may already have taken the request's send out of the count.
  Its end then frees no room: it was put out for nothing, and the request that put it out waits on.
- A request whose worker the load limit counts no more frees no room either.
  Such a worker is not ready, or it holds no report, or it left the list.
- Under `sent.uncached_tokens` a request put out frees what it held of the sum, and the look reads that much.
  Before its send it holds its booked estimate, and after it what its send counts, which can be more or less.
- Where a load limit counts sends under a profile's `sent_ttl_ms`, the end of a request takes no send out of the count.
  So a request that lacks room on such a load limit puts nobody out.

## Load limits

A *load limit* compares how busy each worker of a *pool* is with a limit that you write.
A pool is the workers that serve one model, or one side of them under a prefill-decode plan.
A hold lists up to six load limits under its admission's `load_limits`, grouped by role.
Each role it names lists at least one load limit and belongs to the plan of every binding that names the admission.
The roles are `single`, `prefill`, `decode` and, under the `epd` plan, `encode`.

| Field | What it sets | Default |
|---|---|---|
| `limit` | The most for one worker, in `metrics` units: from 1e-12 to 1e12, `signal.<name>` (read from 1e-12 to 1e12), or `load.max_running`, its running window ([The load limits](admission.md#the-load-limits)). | Required |
| `metrics` | A list of one or more metrics measured against the limit. | Required |
| `metrics[].name` | A `load.` or `sent.` value, `candidate.in_flight` (`single` or `prefill`), `signal.<name>`, `request.prompt_tokens` or `request.max_output_tokens`. No other `request.` or `candidate.` name, and no name twice. | Required |
| `metrics[].multiplier` | What one unit of the value counts. A number above zero, at most 1e15. | `1` |
| `headroom_percent` | The percent of the limit kept free: a whole number from 0 to 99. | `0` |
| `reopen_at_percent` | The percent of its ceiling at which an overloaded worker has capacity again: a whole number from 1 to 100. | `90` |

A worker's *load* is each metric's value times its multiplier, added up on that worker alone.
Its *ceiling* is `(1 - headroom_percent / 100) × limit`.
A worker is *overloaded* once its load reaches its ceiling.
It *has capacity* again once its load falls to `reopen_at_percent` percent of the ceiling and under the ceiling itself.

For a queued band, each required pool needs a worker with room under all limits that count sends.
One held request goes for each worker that has capacity, and the next once that one is placed or given up.
Under `limit: load.max_running`, a worker that states no running window always has capacity.

The profile can steer requests in any band away from overloaded workers.
Requests that arrive together are each checked before any of them is placed, so a burst can pass whole and land on one worker.

Without a `request.` metric, an arriving request's size is not looked at: a worker under its ceiling takes the next request, however large.
Only `order: first-fit` and `order: best-fit` set a held request's size against a worker: [Which requests it holds](#which-requests-it-holds) explains them.

A metric's `name` is one of four kinds: the three worker kinds in [Route by load](route-by-load.md#where-the-numbers-come-from), or a `request.` name:

- A `load.` name is a figure from each worker's load report, such as `load.queued`.
  It stands until the worker's next report, so it still counts work that ended since.
- `sent.requests` and `sent.tokens` count what this gateway sent a worker since that worker's last report.
  A load limit leaves out each send whose request ended, where its host tells that end and its profile sets no `sent_ttl_ms`.
  A controller counts the sends that it decided, for all its gateways.
- A `signal.<name>` is a value that the spec declares under `signals`.
- `request.prompt_tokens` and `request.max_output_tokens` size the request beside a worker metric or signal limit.
  A worker short of room is overloaded for that request alone; the worker's mark stays unchanged.
  They count no send, treat absent `max_tokens` as 0, and follow [The values and the pool](admission.md#the-values-and-the-pool).

One `sent.` name is a load limit's own: [`sent.uncached_tokens`](admission.md#a-requests-size) counts the sent tokens less what the worker holds of them.
It counts never less than `least-load`'s `mean_prefill_tokens`, 1024 by default, nor more than the whole prompt.

A load limit of the `single` role takes it, in a gateway's own process or at a controller.
So does a load limit under `prefill` or `decode` in a gateway's own process or at a controller, where bindings of the plans `pd-pair` and `epd` alone name its admission.
For the `decode` role it counts whole tokens: a decode worker prefills nothing.
One test of the gateway runs it under a controller: a generation over gRPC, under `count-only`.
Four tests of the gateway run it on a pair's `prefill` pool, over gRPC: [What works where](what-works-where.md) lists where each feature runs.

With `view.block_size` unset, a gateway under a controller hashes by the size its controller told last, or 16 tokens where it told none; an explicit `view.block_size` wins.
With another size no block of a prompt matches the controller's index of cache events.

Some rules of a load limit:

- Under a scheduler, each non-`encode` role under `load_limits` requires a limit with a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`.
  Such a load limit counts a request from the moment it is sent, ahead of the next report.
- A load limit that reads `sent.` names alone bounds what is sent between two load reports, not the work in flight.
  A worker's report ends the count of the sends before it, so a request that runs on past the report is counted no more.
- To bound the work in flight, read a `load.` name beside the `sent.` name: the report's own figure then counts that work.
  On `single` or `prefill`, `candidate.in_flight` counts that work, and no report clears it.
- An SMG gateway is a host that tells a request's end: it does so for each request of a binding whose admission has load limits.
- A load report counts at any age.
  A load limit that reads a signal needs that signal's `max_age_ms`.
- A load limit counts only the workers of its pool that a decision could pick.
  A worker that is unhealthy, draining, under a [liveness doubt](glossary.md#how-a-decision-works) or behind an open [circuit breaker](glossary.md#when-a-part-fails) is not counted, and a worker that `not-overloaded` would drop still counts.
- A load limit that reads a `load.` name counts a worker only under a report, and one that reads a signal only under a fresh value of that signal.
- A load limit that reads `sent.` metrics or `candidate.in_flight` alone counts every such worker, with or without a report.
- Where the admission's bindings list worker labels in `labels`, a load limit counts only the workers of its role that carry them.
- A queue can reserve only measured capacity.
  A worker outside that count can still serve requests if it passes the profile's filters.
- The exception: where no worker is registered for the load limit to count, healthy or not, no request is held.
  Each is answered at once, as any request that no worker can take: 503 `no_available_workers`, or on some routes 404 `model_not_found` where the model has no worker at all.
- A load limit of the `encode` role differs: it learns its workers from the requests that carry media, and reads what those workers report.
  [The load limits](admission.md#the-load-limits) has its other rules.
- Encoder limits steer selection without holding tickets.

A failed HTTP poll preserves the previous report.
A successful response omitting a virtual worker's rank withdraws its report: until the rank reports again, it adds no measured capacity and only limits that read no report veto it.
Only a limit that also counts sends can hold a request.
No request of another band is held, but each held request uses one of the `--max-concurrent-requests` places: a hold that fills leaves fewer places for every other request.

## A prefill-decode pair

Under the `pd-pair` plan, list each load limit under the role it reads, `prefill` or `decode`.
[Prefill-decode and encode](prefill-decode-and-encode.md) explains the plan.

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
profiles:
  prefill:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  low_band:
    load_limits:
      prefill:
        - limit: 200000
          metrics:
            - name: load.waiting_uncached_tokens
            - name: sent.tokens
      decode:
        - limit: 750
          metrics:
            - name: load.active_kv_permille
            - name: sent.requests
              multiplier: 10
          reopen_at_percent: 95
    scheduler:
      mode: enforce
      retry_after_s: { min: 20, max: 60 }
      queues:
        - priority: -1
          size: 1000
          timeout_ms: 120000
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: prefill, decode: decode }
    admission: low_band
```

The first load limit holds the bands below 0 while every prefill worker has 200,000 prompt tokens, waiting to be computed or just sent.
The second holds them while every decode worker has 750 per thousand active KV usage, counting each newly sent request as 10.

## Try it in `count-only` first

1. Write the admission, name it on a binding, and leave the scheduler's `mode` out: it defaults to `count-only`.
2. Each request in a band that may wait is then checked, counted as `passed` or `would-hold`, and placed at once.
3. Watch `would-hold`, and each load limit's ratio: [What to watch](#what-to-watch) has the series.
4. Change `limit` or `headroom_percent` until `would-hold` counts the requests that you mean to hold.
5. Then write `mode: enforce`.

A request can wait when no worker in a required pool has room under all limits that count sends.
So the limit to look for is one worker's load at which your interactive requests begin to wait, and you find it on live traffic.

A load limit's ratio shows its workers' loads over their ceilings, added up over the pool, and `would-hold` is counted by admission and band.
A request is judged on each worker by itself, so the ratio can read under 1 while requests wait.

A gateway that runs alone watches its spec file, so each change takes force about a second after the file is written.
Under a controller, the controller pushes a changed spec, and no gateway restarts.

Three things skew the `count-only` counts:

- `share` is one gateway's part of each worker's ceiling: see [Several gateways](#several-gateways).
  At the whole `share`, requests that arrive together each find the same workers with capacity, so `would-hold` reads low under a burst.
  A controller judges at the whole; so does `auto` with no controller, mesh or `--router-selector`.
- No request waits under `count-only`, so a request that finds a worker with capacity counts as `passed`.
  Under `enforce` it would wait behind a request already held for its model.
- Work that `enforce` would have held stays on the workers, and keeps them overloaded for longer.

To go back from `enforce`, write `mode: count-only` again, or take the admission's name off its bindings.
A gateway that runs alone takes that edit from its spec file, and a controller pushes it.
Either way the hold ends at once, and each held request's turn comes.
So as many held requests as the scheduler's cap allows are placed together, and no load limit paces them.

## What the client sees

| Event | Answer |
|---|---|
| The hold is full, or the request's queue is at its `size`. | 429, code `policy_hold_full`, with `Retry-After`. |
| The request waited past its queue's `timeout_ms`. | 429, code `policy_hold_timeout`, with `Retry-After`. |
| A request of a queue with `can_preempt` put this placed request out, before the head of its answer. | 503, code `policy_preempted`, with `X-SMG-Preempted: true` and a `Retry-After` of 1 second. |
| The same, behind the head of a stream and before its first data frame. | The stream ends with no event behind its 200 head. No header marks it: the head has left. |
| The gateway shuts down. | 503, code `server_shutting_down`, with `Retry-After`. |
| Under a controller, over gRPC: the request gets no worker within `--queue-timeout-secs` of the request queue's permit. The wait for its turn between two asks does not count. | 503, code `selection_queue_timeout`, with a `Retry-After` of 2 seconds: see [A held request](what-breaks-when-a-part-fails.md#a-held-request). |

A held request has had no byte sent, even one that will stream its answer, so the gateway can still answer any status.
A client that leaves gives up its place.
Some requests differ where the gateway reaches its workers over gRPC.
For example, a `/v1/responses` request sent with `background: true` and without `stream: true` is answered `queued` before it can be held, unless `--max-background-responses` is 0.
A refusal ends its stored response as `failed`, and it keeps its place after its client leaves.

The two 429s and the shutdown's 503 draw their `Retry-After` from the scheduler's `retry_after_s`, so refused requests do not all retry at once.
One refusal under a controller has a fixed `Retry-After` of 1 second: see [With the gateway's own waits](#with-the-gateways-own-waits).
The gateway does not retry these answers on another worker.

## With the gateway's own waits

The gateway has waits of its own.
Under `enforce` they work with a hold like this:

| The gateway's mechanism | With a hold |
|---|---|
| The priority scheduler, `--priority-scheduler-enabled` | The gateway refuses the two together. |
| The request queue, `--queue-size` and `--queue-timeout-secs` | It stays, ahead of the hold; the time a request is held does not count toward its timeout. |
| The tenant rate limiter, `--tenant-rate-limit-enabled` | It stays, ahead of the hold: a request is charged, then held. |
| The limit of prefill requests in flight, `--prefill-max-inflight-requests-per-worker` | Beside `--policy-spec` the gateway refuses it, with its two queue flags. Under a controller with no `--policy-spec` it stays, after the hold. |
| The decode admission, `--pd-admission-wait-secs` and `--disable-pd-admission` | It stays, after the hold: over gRPC or ZMQ a pair can wait a second time, for a free place on its decode worker. |

A gateway alone refuses a spec whose `enforce` schedulers' caps add up to `--max-concurrent-requests` or more, where that bound is on.
That bound is on by default: 1,024 requests for each core that the gateway can use, 4,096 at the least; a value of 0 switches it off.
Under a controller a scheduler's cap counts for all the gateways, so no gateway refuses a spec by it.
Each gateway there keeps fewer held requests than `--max-concurrent-requests`.
It refuses the next one with a 429 `policy_hold_full`, and a `Retry-After` of 1 second.

Beside `--policy-spec` a request waits for no prefill slot: the start refuses `--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` and `--prefill-queue-timeout-secs`.
It refuses them under a controller too, where the gateway states `--policy-spec`.
In the spec, write the cap as a load limit of the `prefill` role on `candidate.in_flight`, and the wait as a queue of that admission's scheduler.

`candidate.in_flight` counts each pair on its prefill worker from its pick until its prefill ends, and no load report clears it.
A gateway under a controller's address refuses that name: there, write `sent.requests`.
`sent.requests` is no cap on the requests in flight: it counts a send until its request ends or its worker's report states it.

Requests that arrive at the same instant are each checked before any of them is placed, so together they can pass either limit.
Where no request may pass the cap, keep the three flags and state no `--policy-spec`.

Under a controller with no `--policy-spec`, a request whose turn has come can still wait a second time, for a prefill slot under `--prefill-max-inflight-requests-per-worker`.
That limit is off unless its flag is above zero, and it counts the requests in flight on each prefill worker.

## Several gateways

With no controller, each gateway keeps its own hold and its own view of the workers.
`share` is the part of each worker's ceiling that one gateway may use: a number above 0 and at most 1, or `auto`, the default.

Under `auto` a gateway with a mesh or a router selector under Kubernetes discovery (`--router-selector`) takes one part in as many as there are gateways.
It counts the Ready pods under its selector, or without one its mesh's members once per address.
Gateways outside the selector that share the workers are not counted: there, write `share` as a number.

Any other gateway with no controller takes the whole.
Set its `share` to one over the number of gateways, or together they can take a worker to that many times its ceiling.

With no controller, the scheduler's cap bounds each gateway, not all of them together: `share` parts each worker's ceiling, never the cap.

With `share` under 1 a gateway keeps to its part of each worker.
It counts its own requests on a worker divided by the share, beside the work of others that the worker's report states.
An example: under a share of a quarter, a worker whose ceiling is 12 takes three of the gateway's requests, and no fourth.
Where the part is no whole number of requests, the request that reaches it still goes: at 2.25, three go.

So gateways whose shares sum to 1 can still take a worker past its ceiling, by the request that reaches each one's part.

Under a controller, the controller judges each worker once for every gateway, and reads no `share`.

## What to watch

A *ticket* is a held request's place in the order.
The gateway's metrics endpoint shows these series, and a controller shows the same ones on its own:

| Series | What it shows |
|---|---|
| `smg_policy_admission_requests_total{admission,band,result}` | Requests in a band that may wait, by their first answer. |
| `smg_policy_admission_load_limit_use_ratio{admission,model,role,load_limit}` | Its workers' summed load over their summed ceilings. It judges no request. A load limit that counts no worker reads 1; an `encode` load limit that knows none reads 0. |
| `smg_policy_admission_load_limit_workers{admission,model,role,load_limit}` | The workers a load limit counts; 0 means that it counts none, as when no worker is ready. An `encode` load limit also reads 0 while it knows none. |
| `smg_policy_admission_load_limit_workers_without_window{admission,model,role,load_limit}` | The counted workers that state no running window under `limit: load.max_running`. Such a worker always has capacity, and is in neither sum of the ratio. |
| `smg_policy_admission_held{admission}` | The tickets that wait now. Under a controller, a gateway's own can read up to twice the scheduler's cap: see [A held request](what-breaks-when-a-part-fails.md#a-held-request). |
| `smg_policy_admission_wait_seconds{admission}` | How long each held request waited. |
| `smg_policy_admission_tickets_total{admission,band,end}` | Tickets that ended, by how the wait ended. |
| `smg_policy_admission_preempted_total{admission,band,by_band}` | Placed requests put out, by their band and the band that put them out. No label tells one put back from one that ended. Written under `can_preempt`. |

The ratio adds a pool up, and a request is judged on each worker by itself.
So it can read under 1 while requests wait, and over 1 while they pass.
Under a queue's `limit_percent` it still reads the loads over the whole ceilings: the queue's bands are held from their own mark on each worker.

The values of `result`:

| `result` | The request's first answer |
|---|---|
| `passed` | A worker had capacity, and it did not wait. |
| `held` | It got a ticket, and waited. |
| `full` | It was refused, because the hold was full. |
| `band-full` | It was refused, because its queue was at its `size` while the hold had room. Where one queue's `size` is the cap, `full` counts instead. |
| `closed` | It was refused, because the gateway was shutting down. |
| `would-hold` | Under `count-only`: it would have waited, and was placed. |

The values of `end`:

| `end` | How the wait ended |
|---|---|
| `turn` | The request's turn came, and the gateway asked again for a worker. |
| `aged` | The same, where the turn came to a starved request, whether or not another request waited ahead of it. It counts in the place of `turn`. |
| `waited` | The request waited past its longest wait. |
| `closed` | The request was still held at the gateway's shutdown. |
| `client` | The gateway gave the ticket up, as when the client left. |
| `abandoned` | The turn came, and the gateway did not ask again in time. |

Under a controller, a request still held at a gateway's shutdown counts `client` on the controller's page, not `closed`.

No series counts the tickets that wait in one band.
Subtract instead: the band's count of `smg_policy_admission_requests_total` under `held`, less its counts of `smg_policy_admission_tickets_total` under every `end`.
The difference is the band's tickets with no end yet: those that wait, and those whose turn came, until the gateway asks again.
Under a controller, take both from the controller's series: a gateway's own can count a ticket's end with no `held` request.

`role` is the role the load limit stands under: `single`, `prefill`, `decode` or `encode`.
`load_limit` is its index in that role's list, from 0.
The gateway also writes a warning to its log where a load limit's pool counts no worker, and an entry where it counts one again.
It writes one warning for each worker that states no running window under `limit: load.max_running`.
[Admissions](metrics.md#admissions) has every rule of the series.

## What can go wrong

| What | What happens, and what to do |
|---|---|
| The load reports stop. | The last report counts at any age, so a load limit keeps reading it. Only a mixed limit can hold requests for a report. |
| A load limit counts no worker. | No worker qualified (unready, missing report field or fresh signal, or a `limit` signal at most 0). Alert on `smg_policy_admission_load_limit_workers` at 0 with `smg_policy_admission_load_limit_use_ratio` at 1. |
| A gateway under a controller shows no gauge of a load limit. | It hears no load report, so a load limit that reads one counts nothing there: its page shows no gauge, its log no warning. Alert on the controller's series. |
| Requests end sooner than reports come. | Sends can outlast requests when the host reports no end or the profile sets `sent_ttl_ms`. For HTTP workers, shorten `--load-monitor-interval`. |
| A load limit adds `load.running` to `sent.requests`, and requests end sooner than reports come. | `load.running` still counts requests that ended since its report, beside `sent.requests` for those in flight: about twice the requests in service, more as load falls. Find the limit under `count-only`. |
| A load limit's ratio reads over 1. | Under `count-only`, the default, no request waits: each is placed and counted. Under `enforce` only the bands that a queue takes are checked: every other request is sent and counted. |
| A worker's load figures lag behind its work. | A report then misses the newest sends, and the load limit reads low until one does. Set the profile's [`sent_report_delay_ms`](policy-spec.md#the-tally-of-sends) just above that lag. |
| `sent_report_delay_ms` is longer than that lag. | The load limit counts a send beside the report that states it, and reads high by each such send until a report sampled past the delay: requests wait needlessly. |
| One worker fills while others have capacity. | A load limit says whether a request waits, and the profile chooses the worker. Add `has-room` to the profile: [Keep each worker under its size](#keep-each-worker-under-its-size). |
| Requests for higher queues keep arriving, and the lowest band never gets its turn. | The queue's `timeout_ms` bounds the wait; the counts by band show it. A `starvation_threshold_ms` in the band's queue lets the queue's first request go ahead. |
| The hold fills. | A new request that would wait is refused: 429 `policy_hold_full`, counted as `full`. Alert on `full` rising, or on `smg_policy_admission_held` near its cap: the controller's series, where there is one. |
| A queue reaches its `size`. | Its next request is refused the same way and counted as `band-full` under its band, while the other queues still take tickets. |
| A proxy ahead of the gateway ends idle requests. | It ends held ones too; keep each queue's `timeout_ms` under that proxy's idle time. |
| One request is larger than a worker's whole ceiling. | It can pass on arrival. Under `first-fit` and `best-fit` its ticket needs a worker at or below the reopen mark until it starves. |
| A large held request stands first in its queue, with smaller ones behind it. | Under `fifo` it goes first. Until half of `timeout_ms`, `order: first-fit` tries the first 32 against one worker's capacity, and `order: smallest-first` tries its 32 smallest (interleaving up to 3 smaller per arrival-order turn from half of `timeout_ms` or `starvation_threshold_ms`). |
| Work that nobody marked floods the workers. | Unmarked work takes its tenant's `priority`, else the table's `default`. Raise the highest queue priority to that band, or mark the batch work `bulk` with it at -100 or above. |
| A controller gives no answer. | The gateway holds a request that may wait, to its longest wait at most: it waits for an answer still due, or asks again. [Under a controller](admission.md#under-a-controller) has the exceptions. |
| The controller's leader changes. | Gateways ask the new leader again for their held requests. It files old tickets by queue priority, then by number, ahead of new tickets in the same queue. |
| A gateway has not asked the new leader yet. | Until it asks, another request can go ahead of its held one. New arrivals can also fill the hold: a held request that would still wait then gets 429 `policy_hold_full`. |

[The leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) says what else a new leader keeps, and what it does not keep.

## Not built yet

- A `sent.` value in a load limit of the `encode` role: no program counts what it sends to an encode worker, and a spec that uses one is refused.
- `sent.uncached_tokens` in a load limit of the `prefill` or `decode` role, unless `pd-pair` and `epd` bindings alone name its admission: a spec that uses it there is refused.
- [Admissions](policy-spec.md#admissions) lists the other specs that this build refuses, such as two admissions with load limits for one model's requests under one plan.

[Admissions](policy-spec.md#admissions) has every field and rule, and [the admission step](admission.md) is the design.
