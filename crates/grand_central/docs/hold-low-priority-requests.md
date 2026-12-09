# Hold low-priority requests under pressure

This page is for an operator whose batch work and interactive work share the same workers.
Batch requests can fill those workers, and interactive requests then wait behind them.
A *hold* makes low-priority requests wait while the workers are busy, and sends them on once there is room.

In a policy spec, a hold is written in an *admission*: a named block that a binding points to.
A *binding* is the spec's rule that says which requests use which *profile*, and a profile is one way to choose a worker.
Read [How a decision works](how-a-decision-works.md) first, and [Write a policy spec](write-a-spec.md) for the shape of a spec.
An admission can also set rate limits: [Rate limit tenants](rate-limit-tenants.md) covers those.

## What a hold does

1. A spec lists its admissions by name, and a binding points to one.
2. Each request has a *priority band*, a number for how urgent it is, and the admission's queues list the bands that may wait.
3. A request in any other band is never held: it is *placed*, which means that a worker is chosen for it, as before.
4. The admission measures how busy the workers are, with one to four *load limits*.
5. A request in a band that may wait is placed at once while every load limit has room for it, and no request for its model waits ahead of it.
6. Otherwise the gateway holds the request, and sends its client nothing yet.
7. Held requests wait in order: the higher band first, then the earlier arrival.
   Once the first held request of a queue has waited the queue's `starvation_threshold_ms`, it goes ahead of that order where it fits.
8. When there is room again, the first held request is placed like any other.
   Where the room is too small for it and its queue says `order: first-fit`, the earliest requests of that band that fit go ahead of it.
   Under `order: smallest-first`, that band's smallest requests that fit go first.
9. A request that waits past its longest wait is refused, and so is a new one that finds the hold full.
10. At a shutdown, the gateway refuses every request that it still holds.
11. Each queue keeps a longest wait and a cap of its own, for its range of bands: [Which requests it holds](#which-requests-it-holds).

## A worked example

This spec holds the bands below 0 while the workers have four requests each on average, queued or just sent:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: { max: -1 }
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

| Field | Here | What it does |
|---|---|---|
| `load_limits` | one load limit | The load limits, four at most: [Load limits](#load-limits) explains them. |
| `scheduler` | its three words | The hold: its mode, its `Retry-After` and its queues. An admission with a load limit writes one. |
| `mode` | `enforce` | Holds requests; `count-only`, the default, only checks and counts. |
| `retry_after_s` | 10 to 30 | The range of seconds that a refusal's `Retry-After` is drawn from; each end is from 1 to 65535. |
| `queues` | one queue | The queues, four at most. Each holds a range of bands. |
| a queue's `priority` | below 0 | The bands that wait in the queue, from `min` to `max`. A queue that leaves it out takes every band. |
| a queue's `size` | 500 | The most requests the queue holds at once, from 1 to 65535. |
| a queue's `timeout_ms` | 60000 | The longest a request waits in the queue, from 1 to 3599999 milliseconds. |

A scheduler must state `retry_after_s` and `queues`, and each queue its `size` and `timeout_ms`: every other word has a default.
A queue whose `order` is not `fifo` must state `starvation_threshold_ms` too.
The binding switches the admission on by naming it.
An admission that no binding names is off: it checks and counts nothing.
This spec writes only the words that it needs: [Load limits](#load-limits) lists a load limit's other words, and [Admissions](policy-spec.md#admissions) shows the block with every word.

A spec from an earlier release may write words that left this block: it is refused at the first of them, one word at a time.
[The field reference](spec-field-reference.md#the-seven-words-of-the-old-layout) says where each went.
An admission that wrote no `priority` then held the bands below 0 alone, so its queue writes `priority: { max: -1 }`, as the queue above does.

The load limit adds two values for each worker: its queued requests, `load.queued`, and the requests sent to it since its last load report that have not ended, `sent.requests`.
`view.max_report_age_ms` is the longest age at which a load report still counts.
Set it above the time between two reports, or each report goes stale before the next comes.
A gateway that runs alone polls each worker's load every 10 seconds by default: `--load-monitor-interval` sets that in seconds, and `--load-monitor-interval-ms` in milliseconds.
Under a [controller](#where-it-runs) the controller polls, every 10 seconds by default, and its own two flags set that.

The engine looks for room at each load report, and once a second in between.
So a held request's turn can come up to a second after the request that made room for it ended.
Each model's held requests then get their turns in order, at that instant, until one does not fit: under a controller, at all its gateways.
A queue can change that order: [Which requests it holds](#which-requests-it-holds) says how.
Room that a `load.` figure still counts for ended work comes back all at once, at the worker's next report.

A client marks a request as batch work with the header `x-smg-priority: bulk`, which puts it in band -100.

With two workers, the load limit's ceiling is 8: a capacity of 4 for each worker.
Say the workers' last load reports show 3 and 4 queued requests, so the load limit's use is 7.
One `bulk` request is then placed at once: with it the use is 8, which fits, and the load limit is then crossed.
The next `bulk` request waits, because the load limit is crossed.

A request with no such header is placed as before, whatever the load limit shows.
By default a load limit clears once its use falls to nine tenths of its ceiling, here 7.2: [Load limits](#load-limits) explains `reopen`.
The use counts whole requests, so the load limit clears when later reports or the ends of sent requests bring it down to 7, and the waiting request is placed.

An SMG gateway runs this spec: start it with `--grand-central on --policy-spec FILE`, and leave `--priority-scheduler-enabled` off.
[Run Grand Central inside the gateway](run-in-the-gateway.md) has the flags, and [Try it in five minutes](try-it.md) shows a start over two mock workers.

The spec takes the place of the gateway's routing flags, and the start refuses each of them beside it.
To keep the routing that you run now, start from the spec that your flags mean: `--print-policy-spec` prints it.
Add the `admissions` block to that file, and name the admission on each binding whose requests may wait.
A load limit that reads a `load.` name needs `view.max_report_age_ms` there too.

## Keep each worker under its size

A load limit counts a pool, the workers that serve one model, and no single worker.
While the pool has room, the profile alone chooses the worker.
A picker such as `power-of-two` compares two workers at random, so it can choose a full one while another has room.
The `has-room` filter bounds one worker, by a rule of the same kind.
This spec adds one to the worked example's profile, with the load limit's own `used`:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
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
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: { max: -1 }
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
| A program that links the library | Yes, where it states its requests' bands (`stating_priorities`). | Yes, where it also keeps a held request until its turn (`holding_requests`). |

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

A request's priority band is its *class* as a number.
The gateway reads the class from the request's `x-smg-priority` header, and caps it at the highest class that the caller's *tenant* may use.
A tenant is one caller, as the gateway knows it.

| Class | Band |
|---|---|
| `system` | 200 |
| `interactive` | 100 |
| `default` | 0 |
| `bulk` | -100 |

A request with no such header, or with a value that is not a class, is `default`.
`--priority-scheduler-default-max-class` sets the highest class for every tenant, and its default is `default`.
With that default, a header of `interactive` or `system` counts as `default`.
The file that `--priority-scheduler-config` points to can set another class for one tenant.
The gateway reads both with its priority scheduler off too.

A queue's `priority` sets the bands that wait in it, from `min` to `max`.
`{ max: -1 }` is every band below 0: such a queue holds `bulk` requests, and never a request with no class.
A range that includes band 0 holds unmarked requests too.
A queue that leaves `priority` out takes every band, so it is its scheduler's one queue.
A request whose band no queue takes is never held.

A scheduler lists one to four queues, and each states its `size` and its `timeout_ms`: its cap and its longest wait.
No band stands in two queues, and the queues' ranges leave no band between them.
Every whole number is a band, so a scheduler that holds band 100 and band -100 holds each band between them too, in one of its queues.
A request of a queue at its `size` is refused as at a full hold, while the other queues' requests are still held.

To give `interactive`, band 100, and `bulk`, band -100, a queue each, a third queue takes the bands between them:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: { min: 100, max: 100 }
          size: 100
          timeout_ms: 10000
        - priority: { min: -99, max: 99 }
          size: 300
          timeout_ms: 60000
        - priority: { max: -100 }
          size: 100
          timeout_ms: 600000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

The middle queue holds band 0, so an unmarked request waits in it too.
A request is of band 100 only where its tenant may state `interactive`.
A `system` request, band 200, falls in no queue: where its tenant may state it, this admission never holds it.

The example leaves out the scheduler's `size`, a load limit's `pool`, `headroom` and `reopen` and each queue's `order` and `can_preempt`: they keep their defaults.
It leaves out each queue's `starvation_threshold_ms` and `reserved_share` too, so no queue ages or reserves.

The scheduler's own `size` bounds every queue together.
Left out, that cap is the sum of the queues' sizes.

A queue can also state `starvation_threshold_ms`: the age at which its first waiting request is starved.
Where room opens, a starved request that fits goes ahead of every higher band, and ahead of a request that arrives.
A queue that states no threshold does not age.

A queue's `order` says which waiting request of a band goes next: `fifo`, the default, or `first-fit`, `best-fit`, `smallest-first` or `tenant-fair`, each of which needs the queue's `starvation_threshold_ms`.
Under `first-fit`, where the first held request does not fit, the earliest of its band's first 32 that fits goes, then the next, while room lasts.
Under `best-fit`, whenever room opens, the one of its band's first 32 that fits and fills the tightest load limit best goes, then the next.

Under `smallest-first`, the smallest of its band's 32 smallest that fits goes, then the next, while room lasts.
A request's size is its tokens left to prefill where a load limit of the admission reads them, and else its prompt's tokens.
Where none of those 32 fits, the band's earliest request goes if it fits, as under every order.

Under `tenant-fair` the band's tenants take turns: the next tenant whose earliest request fits goes, and requests of no tenant take turns as one.

Under every order, no request passes one that has waited the queue's threshold, and no request of a lower band passes this way.
A request that arrives takes its place behind the waiting requests of its band, and the order may then choose it.
[Admissions](policy-spec.md#admissions) has a queue's fields and rules.

This admission holds band 0 too, and gives the bands below 0 a longer wait and a cap of their own:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      size: 500
      queues:
        - priority: { min: 0, max: 0 }
          size: 500
          timeout_ms: 60000
        - priority: { max: -1 }
          size: 100
          timeout_ms: 600000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

A request of a band below 0, such as `bulk`, waits ten minutes at most there, and the hold keeps 100 of them at most.
An unmarked request is of band 0, the first queue's: it waits that queue's `timeout_ms` at most, a minute.
With `--priority-scheduler-default-max-class` at its default, a request marked `interactive` or `system` is of band 0 too, so this admission holds it as well.
The scheduler's `size`, 500, bounds both queues together.

This example leaves out a load limit's `pool`, `headroom` and `reopen` and each queue's `order` and `can_preempt`: they keep their defaults.
It leaves out each queue's `starvation_threshold_ms` and `reserved_share` too, so neither queue ages or reserves.

A queue may also state `reserved_share`, a share of every load limit that the queues under it leave free.
A request of such a lower queue waits at its own part of a load limit, while the queue's bands and those above them are still placed.
A starved request is the exception: it is tried against the load limit's whole ceiling.
A queue reserves only where another queue's band lies under it: the example's second queue, `{ max: -1 }`, runs to the lowest band, so it may not.

A queue may also say `can_preempt: true`.
A request of its bands that would wait then puts out one placed request of a lower queue, as far as that queue's `preemptible` reaches.
A queue's `preemptible` is `never` where it writes none, and nobody puts its requests out.
Under `before_first_byte` a request is put out while it has sent no data frame of its answer, and under `always` at any time.

The engine puts a request back where it is put out before its first data frame.
Its host's wait ends with a ticket, the first of the request's own queue.
A program that links the library takes that ticket, and places the request again at its turn.
An SMG gateway alone does the same: [What the client sees](#what-the-client-sees) has its answers.
Under a controller no request is put back.

In an SMG gateway a request whose worker has answered in full keeps that answer: it is not put back.
A model call that the tenant rate limiter has settled is not run again either: it is charged once.
A tool loop goes on from such a call to its tool, and its next model call asks its place anew.
A request that was put back and has not asked again when a spec with no `can_preempt` comes in force asks as a new arrival.

Only a request whose host waits for that word can be put out.
An SMG gateway waits for it, alone and under a controller.
Alone it waits until a stream's first chunk, and to the stream's end where the queue says `always`.
Under a controller it waits until the answer's head, so it reads a queue's `always` as `before_first_byte` there.
No test of the gateway runs it under a controller yet: [What works where](what-works-where.md) lists where each feature runs.

Some requests are never put out there.
One is a request past its first placement: a tool loop behind its first model call, or a request that the gateway places again on another worker.
The others are a realtime call, socket or set-up, a `/v1/responses` request with `background: true`, and a streamed one that runs tools.
A stream whose first event does not wait for its worker, such as a `/v1/messages` stream, has sent text from that event on.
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

A request that is put back keeps its queue's `timeout_ms`, less what it waited on a ticket before.
No ticket of its band passes it, it is filed over either cap, and it is not put out again.
Under `always` a request put out behind its first byte ends: its host ends the stream with an error.
Under a controller a queue's `never` holds, its `always` reads as `before_first_byte`, and no request is put back.

This admission gives its upper queue `can_preempt` among its words, and its lower queue `preemptible`:

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: { min: 0, max: 100 }
          size: 300
          timeout_ms: 30000
          reserved_share: 0.2
          starvation_threshold_ms: 10000
          order: first-fit
          can_preempt: true
        - priority: { max: -1 }
          size: 100
          timeout_ms: 600000
          preemptible: before_first_byte
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
```

| Field | Here | What it does |
|---|---|---|
| a queue's `reserved_share` | 0.2 | A fifth of every load limit stays free of the queue under it, but for a starved request. |
| a queue's `starvation_threshold_ms` | 10000 | A request that has waited ten seconds is starved: it is tried ahead of every higher band. |
| a queue's `order` | `first-fit` | Where the queue's first waiting request does not fit, the earliest of its band's first 32 that fits goes. |
| a queue's `can_preempt` | `true` | A request of bands 0 to 100 that would wait puts out one placed request of a band below 0. |
| a queue's `preemptible` | `before_first_byte` | A placed request of a band below 0 can be put out until its first byte. |

The first queue holds bands 0 to 100, and the second every band below 0.
So a request of the first may put out a placed request of the second.

This example leaves out the scheduler's `size` and a load limit's `pool`, `headroom` and `reopen`: they keep their defaults.
Its lower queue leaves out `reserved_share`, `starvation_threshold_ms`, `order` and `can_preempt` too: they keep their defaults.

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
  A worker that reports no more holds the room until its report goes stale.
- Under load limits of `sent.` names alone, a load report may already have taken the request's send out of the count.
  Its end then frees no room: it was put out for nothing, and the request that put it out waits on.
- A request whose worker the load limit counts no more frees no room either.
  Such a worker is not ready, or its report went stale, or it left the list.
- Under `sent.uncached_tokens` an end frees what the request really still held, which can be less than its booked estimate.
- Where a load limit counts sends under a profile's `sent_ttl_ms`, the end of a request takes no send out of the count.
  So a request that lacks room on such a load limit puts nobody out.

## Load limits

A *load limit* compares how busy a *pool* is with a capacity that you write.
A pool is the workers that serve one model, or one side of them under a prefill-decode plan.
A hold lists one to four load limits, under its admission's `load_limits`.

| Field | What it sets | Default |
|---|---|---|
| `pool` | The side whose workers the load limit reads: `single`, `prefill` or `decode`, or `encode` under the `epd` plan. | `single`, for a binding that picks one worker |
| `used` | Named values of each worker, each with a coefficient. | Required |
| `capacity_per_worker` | One worker's capacity: a number above zero, or `signal.<name>`. | Required |
| `headroom` | The share of the capacity kept free, from 0 to under 1. | `0` |
| `reopen` | The share of the ceiling at which a crossed load limit clears, above 0 and at most 1. | `0.9` |

A load limit's *use* is `used`, added up over the workers that the load limit counts.
Its *ceiling* is `(1 - headroom) × capacity_per_worker`, added up the same way.
A load limit is *crossed* once its use reaches its ceiling, and it clears once its use falls to `reopen` times the ceiling.
A load limit has room for a request while it is not crossed, and the request does not take its use past its ceiling.
While a load limit is crossed, a new request of a band that may wait is held, and no held request is placed.

Only a request of a band that may wait is checked against a load limit.
Every other request is sent and counted all the same, so the use can stand over the ceiling.

A request larger than a load limit's whole ceiling is an exception: [What can go wrong](#what-can-go-wrong) says when a load limit has room for it.

`used` takes three kinds of name, and [Route by load](route-by-load.md#where-the-numbers-come-from) lists them:

- A `load.` name is a figure from each worker's load report, such as `load.queued`.
  It stands until the worker's next report, so it still counts work that ended since.
- `sent.requests` and `sent.tokens` count what this gateway sent a worker since that worker's last report.
  A load limit leaves out each send whose request ended, where its host tells that end and its profile sets no `sent_ttl_ms`.
  A controller counts the sends that it decided, for all its gateways.
- A `signal.<name>` is a value that the spec declares under `signals`.

One `sent.` name is a load limit's own: [`sent.uncached_tokens`](admission.md#a-requests-size) counts the sent tokens less what the worker holds of them.
It counts never less than `least-load`'s `mean_prefill_tokens`, 1024 by default, nor more than the whole prompt.

A load limit of the `single` pool takes it, in a gateway's own process or at a controller.
So does one of the `prefill` or `decode` pool in a gateway's own process, where bindings of the plans `pd-pair` and `epd` alone name its admission.
On the `decode` pool it counts whole tokens: a decode worker prefills nothing.
One test of the gateway runs it under a controller: a generation over gRPC, under `count-only`.
Four tests of the gateway run it on a pair's `prefill` pool, over gRPC: [What works where](what-works-where.md) lists where each feature runs.

Under a controller, set `view.block_size` to the size of your workers' cache blocks where that is not 16: a gateway there hashes a prompt by the spec's size.
With another size no block of a prompt matches the controller's index of cache events.

Some rules of a load limit:

- Where an admission has load limits, at least one reads `sent.requests`, `sent.tokens` or `sent.uncached_tokens`.
  Such a load limit counts a request from the moment it is sent, ahead of the next report.
- A load limit that reads `sent.` names alone bounds what is sent between two load reports, not the work in flight.
  A worker's report ends the count of the sends before it, so a request that runs on past the report is counted no more.
- To bound the work in flight, read a `load.` name beside the `sent.` name: the report's own figure then counts that work.
- An SMG gateway is a host that tells a request's end: it does so for each request of a binding whose admission has load limits.
- A load limit that reads a `load.` name needs `view.max_report_age_ms`, the longest age of a report that still counts.
  A report no older than that is *fresh*.
  A load limit that reads a signal needs that signal's `max_age_ms`.
- A load limit counts only the workers of its pool that a decision could pick.
  A worker that is unhealthy, draining, under a [liveness doubt](glossary.md#how-a-decision-works) or behind an open [circuit breaker](glossary.md#when-a-part-fails) is in no sum, and an overloaded worker still counts.
- A load limit that reads a `load.` name counts a worker only under a fresh report, and one that reads a signal only under a fresh value of that signal.
- A load limit that reads `sent.` terms alone counts every such worker, with or without a report.
- Where the admission's bindings list worker labels in `labels`, a load limit counts only the workers of its side that carry them.
- A load limit that counts no worker has no room: this happens under stale reports, and where no worker can be picked.
- The exception: where no worker is registered for the load limit to count, healthy or not, no request is held.
  Each is answered at once, as any request that no worker can take: 503 `no_available_workers`, or on some routes 404 `model_not_found` where the model has no worker at all.
- A load limit of the `encode` pool differs: it learns its workers from the requests that carry media, and reads what those workers report.
  [The load limits](admission.md#the-load-limits) has its other rules.
- While an `encode` load limit knows no encode worker, it holds back no request.
  That is so before the first request with media, and again after each change of the model's workers, until the next such request.
  A worker that joins or leaves is such a change.

So when the load reports stop, a load limit that reads a `load.` name has no room.
Under `enforce` no request of a band that may wait is then placed: each waits, up to its longest wait.
No request of another band is held, but each held request uses one of the `--max-concurrent-requests` places: a hold that fills leaves fewer places for every other request.

## A prefill-decode pair

Under the `pd-pair` plan, each load limit says which side it reads, with `pool`.
[Prefill-decode and encode](prefill-decode-and-encode.md) explains the plan.

<!-- a host that holds requests -->
```yaml
apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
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
      - pool: prefill
        used: { load.waiting_uncached_tokens: 1, sent.tokens: 1 }
        capacity_per_worker: 200000
      - pool: decode
        used: { load.active_kv_permille: 1 }
        capacity_per_worker: 750
        reopen: 0.95
    scheduler:
      mode: enforce
      retry_after_s: { min: 20, max: 60 }
      queues:
        - priority: { max: -1 }
          size: 1000
          timeout_ms: 120000
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: prefill, decode: decode }
    admission: low_band
```

The first load limit holds the bands below 0 while the prefill workers each have 200,000 prompt tokens on average, waiting to be computed or just sent.
The second holds them while the decode workers' active cache use, `load.active_kv_permille`, averages 750 in a thousand.
Both load limits must have room for a request, or it is held.

## Try it in `count-only` first

1. Write the admission, name it on a binding, and leave the scheduler's `mode` out: it defaults to `count-only`.
2. Each request in a band that may wait is then checked, counted as `passed` or `would-hold`, and placed at once.
3. Watch `would-hold`, and each load limit's use against its ceiling: [What to watch](#what-to-watch) has the series.
4. Change `capacity_per_worker` or `headroom` until `would-hold` counts the requests that you mean to hold.
5. Then write `mode: enforce`.

The hold begins where a load limit's use reaches its ceiling.
So the ceiling to look for is the use at which your interactive requests begin to wait, and you find it on live traffic.
A load limit's ratio shows its use over its ceiling at any hour, and `would-hold` is counted by admission and band.
A gateway that runs alone watches its spec file, so each change takes force about two seconds after the file is written.
Under a controller, the controller pushes a changed spec, and no gateway restarts.

Three things skew the `count-only` counts:

- `share` is the part of a load limit's room that one gateway may use, and [Several gateways](#several-gateways) explains it.
  At the whole `share`, requests that arrive together are checked against the same room, so `would-hold` reads low under a burst.
  The default, `auto`, reads the whole in this build.
- No request waits under `count-only`, so a request that fits counts as `passed`.
  Under `enforce` it would wait behind a request already held for its model.
- Work that `enforce` would have held stays on the workers, and keeps the load limits crossed for longer.

To go back from `enforce`, write `mode: count-only` again, or take the admission's name off its bindings.
A gateway that runs alone takes that edit from its spec file, and a controller pushes it.
Either way the hold ends at once, and each held request's turn comes.
So as many held requests as the scheduler's cap allows are placed together, and no load limit paces them.

## What the client sees

| Event | Answer |
|---|---|
| The hold is full, or the request's queue is at its `size`. | 429, code `policy_hold_full`, with `Retry-After`. |
| The request waited past its queue's `timeout_ms`. | 429, code `policy_hold_timeout`, with `Retry-After`. |
| A request of a queue with `can_preempt` put this placed request out while its client had received nothing: ahead of a whole answer, or ahead of a stream's first chunk. | No refusal. It is stopped at its worker and waits again, first among the waiting requests of its own priority in its queue. A stream's head waits for that chunk. |
| The same, behind a stream's first chunk, where the request's queue says `preemptible: always`. | An event on its way goes whole, then the stream ends with its API's error event under the code `policy_preempted`. A stream that is no event stream is cut. |
| The same, for a request that cannot be put back: the gateway is under a controller, or the engine could file the request no ticket. | 503, code `policy_preempted`, with `X-SMG-Preempted: true` and a `Retry-After` of 1 second. Under a controller no stream is put out behind its head. |
| The gateway shuts down. | 503, code `server_shutting_down`, with `Retry-After`. |
| Under a controller, over gRPC: the request gets no worker within `--queue-timeout-secs` of the request queue's permit. The wait for its turn between two asks does not count. | 503, code `selection_queue_timeout`, with a `Retry-After` of 2 seconds: see [A held request](what-breaks-when-a-part-fails.md#a-held-request). |

A held request has had no byte sent, even one that will stream its answer, so the gateway can still answer any status.
A client that leaves gives up its place.

A stream that a queue may put out sends its 200 head with its first chunk, not ahead of it.
Until then its client reads nothing, and no keep-alive comment either.
A client or a proxy that times out on a silent connection now counts the wait for the first chunk.
That holds on a gateway with no controller, for a request whose queue says `before_first_byte` or `always` under a queue with `can_preempt`.

Under `always` an event stream that is put out inside an event sends the rest of that event first, whatever its size.
It waits for that rest with no bound in time: until its worker ends the event, ends its stream or fails.
It reads an event's end at a blank line of LF or of CRLF line ends: a stream that ends its events another way runs to its own end.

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
| The tenant rate limiter, `--tenant-rate-limit-enabled` | It stays, ahead of the hold: a request is charged, then held. A request that is put back is charged once, with the one exception below. |
| The limit of prefill requests in flight, `--prefill-max-inflight-requests-per-worker` | It stays, after the hold: a request whose turn has come waits for a prefill slot like any other. |

The exception is a gRPC stream that is put back behind its head and ahead of its first chunk.
It is charged its first run's input estimate beside its second run's usage.
The limiter refuses that second run, with 429, where the tenant's budget does not hold both estimates.

A gateway alone refuses a spec whose `enforce` schedulers' caps add up to `--max-concurrent-requests` or more, where that bound is on.
That bound is on by default: 1,024 requests for each core that the gateway can use, 4,096 at the least; a value of 0 switches it off.
Under a controller a scheduler's cap counts for all the gateways, so no gateway refuses a spec by it.
Each gateway there keeps fewer held requests than `--max-concurrent-requests`.
It refuses the next one with a 429 `policy_hold_full`, and a `Retry-After` of 1 second.

A request whose turn has come can wait a second time, for a prefill slot under `--prefill-max-inflight-requests-per-worker`.
That limit is off unless its flag is above zero, and it counts the requests in flight on each prefill worker.

## Several gateways

With no controller, each gateway keeps its own hold and its own view of the workers.
`share` is the part of a load limit's room that one gateway may use: a number above 0 and at most 1, or `auto`, the default.
In this build a gateway states no count of gateways, so `auto` reads the whole.
Set `share` to one over the number of gateways, or together they can pass that many times the room.
The scheduler's cap then bounds each gateway, not all of them together.

A gateway's part is `share` of what the workers' reports leave of the ceiling, and its requests that no report states yet count against it.
A gateway keeps its other requests inside its part, and one request more may pass the part where the room holds it.
So a request that asks more than one gateway's part still gets its turn.

Gateways whose shares sum to 1 can still exceed the room, by one request each.
A request can be as large as the room, so at the worst that is as many rooms as there are gateways.

Under a controller, the controller counts the room once for every gateway, and reads no `share`.

## What to watch

A *ticket* is a held request's place in the order.
The gateway's metrics endpoint shows these series, and a controller shows the same ones on its own:

| Series | What it shows |
|---|---|
| `smg_policy_admission_requests_total{admission,band,result}` | Requests in a band that may wait, by their first answer. |
| `smg_policy_admission_load_limit_use_ratio{admission,model,load_limit}` | A load limit's use over its ceiling; at 1 it is crossed. A load limit that counts no worker reads 1; an `encode` load limit that knows none reads 0. |
| `smg_policy_admission_load_limit_workers{admission,model,load_limit}` | The workers a load limit counts; 0 means that it counts none, as when every report is stale. An `encode` load limit also reads 0 while it knows none. |
| `smg_policy_admission_held{admission}` | The tickets that wait now. Under a controller, a gateway's own can read up to twice the scheduler's cap: see [A held request](what-breaks-when-a-part-fails.md#a-held-request). |
| `smg_policy_admission_wait_seconds{admission}` | How long each held request waited. |
| `smg_policy_admission_tickets_total{admission,band,end}` | Tickets that ended, by how the wait ended. |
| `smg_policy_admission_preempted_total{admission,band,by_band}` | Placed requests put out, by their band and the band that put them out. No label tells one put back from one that ended. Written under `can_preempt`. |

Under a queue's `reserved_share` the ratio is still the use over the whole ceiling: a band under the reserve is held from its own part of it, under 1.

The values of `result`:

| `result` | The request's first answer |
|---|---|
| `passed` | It fit, and did not wait. |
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

No series counts the tickets that wait in one band.
Subtract instead: the band's count of `smg_policy_admission_requests_total` under `held`, less its counts of `smg_policy_admission_tickets_total` under every `end`.
The difference is the band's tickets with no end yet: those that wait, and those whose turn came, until the gateway asks again.
Under a controller, take both from the controller's series: a gateway's own can count a ticket's end with no `held` request.

`load_limit` is the load limit's place in its list, from 0.
The gateway also writes a log entry where a load limit crosses or clears, and a warning where a load limit's pool counts no worker.
[Admissions](metrics.md#admissions) has every rule of the series.

## What can go wrong

| What | What happens, and what to do |
|---|---|
| The load reports stop. | A load limit that reads a `load.` name has no room: under `enforce` each request that may wait is held. Alert on `smg_policy_admission_load_limit_workers` at 0 with `smg_policy_admission_load_limit_use_ratio` at 1. |
| A gateway under a controller shows no gauge of a load limit. | It hears no load report, so a load limit that reads one counts nothing there: its page shows no gauge, its log no warning. Alert on the controller's series. |
| Requests end sooner than reports come. | A load limit counts a send past its request's end where the host tells no end or the profile sets `sent_ttl_ms`, and reads high; read loads more often with `--load-monitor-interval`. |
| A load limit adds `load.running` to `sent.requests`, and requests end sooner than reports come. | `load.running` still counts requests that ended since its report, beside `sent.requests` for those in flight: about twice the requests in service, more as load falls. Find the ceiling under `count-only`. |
| A load limit's ratio reads over 1. | Under `count-only`, the default, no request waits: each is placed and counted. Under `enforce` only the bands that a queue takes are checked: every other request is sent and counted. |
| A worker's load figures lag behind its work. | A report then misses the newest sends, and the load limit reads low until one does. Set the profile's [`sent_report_delay_ms`](policy-spec.md#the-tally-of-sends) just above that lag, where a stage reads the tally. |
| `sent_report_delay_ms` is longer than that lag. | The load limit counts a send beside the report that states it, and reads high by each such send until a report sampled past the delay: requests that fit wait. |
| One worker fills while others have room. | A load limit counts the pool, and the profile chooses the worker. Add `has-room` to the profile: [Keep each worker under its size](#keep-each-worker-under-its-size). |
| Higher bands keep arriving, and the lowest never gets its turn. | The queue's `timeout_ms` bounds the wait; the counts by band show it. A `starvation_threshold_ms` in the band's queue lets the queue's first request go ahead. |
| The hold fills. | A new request that would wait is refused: 429 `policy_hold_full`, counted as `full`. Alert on `full` rising, or on `smg_policy_admission_held` near its cap: the controller's series, where there is one. |
| A queue reaches its `size`. | Its next request is refused the same way and counted as `band-full` under its band, while the other queues still take tickets. |
| A proxy ahead of the gateway ends idle requests. | It ends held ones too; keep each queue's `timeout_ms` under that proxy's idle time. |
| One request is larger than a load limit's whole ceiling. | By an exception, the load limit has room for it while its use is at most `reopen` times the ceiling. Until then it waits. |
| The first held request does not fit, and smaller ones of its band behind it would. | Under `fifo` they wait. Under `order: first-fit`, those among the band's first 32 pass it, and under `order: smallest-first` those among its 32 smallest, until it has waited the queue's threshold. |
| Work that nobody marked floods the workers. | A queue of the bands below 0 does not hold band 0; widen its `priority`, or mark the batch work `bulk`. |
| A controller gives no answer. | The gateway holds a request that may wait, to its longest wait at most: it waits for an answer still due, or asks again. [Under a controller](admission.md#under-a-controller) has the exceptions. |
| The controller's leader changes. | Gateways ask the new leader again for their held requests. Once asked, an old leader's ticket keeps its place: by band, then by number, ahead of the new leader's own. |
| A gateway has not asked the new leader yet. | Until it asks, another request can go ahead of its held one. New arrivals can also fill the hold: a held request that would still wait then gets 429 `policy_hold_full`. |

[The leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) says what else a new leader keeps, and what it does not keep.

## Not built yet

- A `sent.` value in a load limit of the `encode` pool: no program counts what it sends to an encode worker, and a spec that uses one is refused.
- `sent.uncached_tokens` in a load limit of the `prefill` or `decode` pool, unless `pd-pair` and `epd` bindings alone name its admission: a spec that uses it there is refused.
  A controller refuses it on those two pools, whatever names the admission.
- [Admissions](policy-spec.md#admissions) lists the other specs that this build refuses, such as two admissions with load limits for one model's requests under one plan.

[Admissions](policy-spec.md#admissions) has every field and rule, and [the admission step](admission.md) is the design.
