# Route by load

<!-- documents: 2 -->

This page is for an operator who wants requests to go to the least busy worker.
It shows which numbers Grand Central knows about each worker, and which scorers and pickers turn them into a choice.
It also covers the counting of requests sent since a worker last reported, which decides how fresh the choice is.
[The stages page](stages.md) has every stage's full rules.

## A worked example

This profile gives each worker a cost from its queue, and counts a request just sent like a queued one:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - least-cost:
          terms: { load.queued: 1, sent.requests: 1 }
          unreported: missing-as-zero
    pick: best
```

`least-cost` adds up the `terms` it is given: here 1 for each queued request, and 1 for each request sent since the worker's last report.
`unreported: missing-as-zero` counts a value that a worker did not report as zero.
`best` picks the worker with the highest score.

Take two workers when a request arrives:

| Worker | Queued in its last report | Sent since that report | Cost |
|---|---|---|---|
| A | 2 | 2 | 2 + 2 = 4 |
| B | 3 | 0 | 3 + 0 = 3 |

B has the lowest cost, so it scores 1, and `best` picks it.
A has the highest cost, so it scores 0.
A cost between the two would score between 0 and 1.
A looked less busy in its report, but two requests went to it since.
So a report alone is out of date, and the requests sent since it make the choice fresh.

## Where the numbers come from

Grand Central reads three kinds of number about a worker:

| Kind | Names in a spec | Where it comes from |
|---|---|---|
| The worker's load report | `load.running`, `load.queued`, `load.waiting_uncached_tokens`, `load.kv_usage_permille`, `load.active_kv_permille`, `load.resident_tokens` | Polled from the worker, or pushed by the worker on a stream it keeps open. |
| Requests sent since that report | `sent.requests`, `sent.tokens` | Counted by Grand Central as its gateway sends. |
| Requests in flight | `candidate.in_flight` | Counted by the gateway. |

gRPC workers push their load on the `SubscribeKvEvents` stream.
The gateway polls HTTP workers every 10 seconds by default.
Set the HTTP interval in seconds with `--load-monitor-interval` or in milliseconds with `--load-monitor-interval-ms` (minimum 100 ms).
`load.resident_tokens` is there only when the worker's report counts it.

A few words on this page need explaining:

- Requests in flight are the requests sent to a worker that have not ended.
- A rank is one copy of the model inside a worker that runs several of them.
  A worker's report lists each rank, and Grand Central adds their counts up.
- Resident tokens are the context tokens of every request a worker is serving: each prompt, and the output written so far.
- A worker's KV cache is the memory where it keeps the computed state of its prompts.
  Active KV usage is the share of it that the running requests use.
  A cached prefix that the worker can drop does not count.

A spec can also declare named values of its own under `signals`, and read each as `signal.<name>`:

| Field | Meaning | Default |
|---|---|---|
| `unit` | The unit that the worker's report must give, compared byte for byte. | Required |
| `max_age_ms` | The oldest value that still counts. | No limit |
| `across_ranks` | How a worker of several ranks makes one value: `sum`, `max`, `min` or `mean`. | `sum` |

A spec may declare up to 64 signals.
[Signals](policy-spec.md#signals) has the rules for a name and a unit.
A signal has a value only where the worker's load report gives one under that name and unit.
Two names work with no change to a worker: `kv_tokens_used` and `kv_tokens_capacity`, in the unit `tokens`, come from the token counts of a report that has them.
[Named signals](extending.md#named-signals) has the rules for the values of a report.

### Old reports

Set `view.max_report_age_ms` to stop counting reports older than that many milliseconds.
A report exactly at the limit still counts.
For an older report, `least-load`, `resident-work`, `least-cost` and a `has-room` rule each treat the worker as unreported.
`least-load` and `resident-work` then start it at the best reported worker's cost, and add the cost of its own requests in flight.
`least-cost` follows its `unreported` setting, and a `has-room` rule finds no room.

A [load limit](#the-overload-check-is-separate) that reads `load.` metrics also respects this age.
Without an age limit the latest record counts until the worker replaces or withdraws it.
[The age of a load report](policy-spec.md#the-age-of-a-load-report) lists every stage that reads it.

## Choose a scorer

| Scorer | What it favors | Parameters besides `weight` |
|---|---|---|
| `least-load` | The shortest estimated wait. | `kv_pressure_weight`, `mean_prefill_tokens`, `default_throughput` |
| `least-requests` | The fewest requests in flight. | none |
| `resident-work` | The least work on the worker: resident tokens and requests. | `request_tokens`, required |
| `least-cost` | The lowest sum of the terms you name. | `terms`, `margin`, `unreported` |

**`least-load`** estimates how long a new request would wait on each worker.
It divides the worker's queued and running work, in tokens, by its drain rate: the tokens a second it works off.
It adds a penalty that grows as active KV usage nears full.
Where no worker reports at all, it compares the counts of requests in flight.
A request whose prompt size is not known when it is sent counts as `mean_prefill_tokens` tokens.

| Parameter | Default |
|---|---|
| `kv_pressure_weight` | 0.15 |
| `mean_prefill_tokens` | 1024; on `single` workers, reported running and unreported in-flight requests beside reporting peers count a quarter of this, while unsized queued or sent requests and other roles count it whole |
| `default_throughput` | 2000 tokens a second, always used for `single` and `decode` workers; other roles without a live rate use the eligible peer mean, falling back to this default |

**`resident-work`** adds a worker's resident tokens and `request_tokens` for each of its requests.
When no report counts resident tokens, it uses the counts of requests in flight.

**`least-cost`** adds each named value times its coefficient.
A coefficient may be negative, but not zero.

`margin` says how far above the lowest cost a worker still scores 1, and it is zero by default.
`margin: 5` keeps every worker within 5 of the lowest cost at a score of 1.
`margin: { absolute: 5, relative: 0.1 }` adds a tenth of the lowest cost to that 5.
With a lowest cost of 30, the limit is then 30 + 5 + 3 = 38.

`unreported` says what a worker costs when its report lacks a value that a term names.
It is required when a term reads a report or a signal:

- `missing-as-zero` counts the missing value as zero, and still adds the worker's other terms, its `sent.` terms among them.
- `{ over-least: { request_cost: 13 } }` gives such a worker the lowest reported cost, plus 13 for each of its requests in flight.

## Choose a picker

| Picker | How it picks |
|---|---|
| `best` | The highest score; a tie is broken at random, by a seed drawn anew for each decision. |
| `power-of-two` | Picks two workers at random and takes the one with the better score; it needs a scorer. |
| `count-first` | The fewest requests in flight, then the highest score. |
| `power-of-two-count-first` | Picks two workers at random and takes the one with fewer requests in flight; it needs a scorer. |

A preset is a complete spec under a name, and [Presets](presets.md) shows each one.
The `least_load` preset uses `least-load` with `best`.
The `power_of_two` preset is the gateway's `--policy power_of_two`.
The gateway's `--power-of-two-load-metric` chooses one of its [four forms](presets.md#the-forms-of-power_of_two):

| `--power-of-two-load-metric` | Scorer | Picker |
|---|---|---|
| `expected_wait`, the default | `least-load` | `power-of-two` |
| `requests` | `least-load` | `power-of-two-count-first` |
| `least_requests` | `least-load` | `count-first` |
| `resident_tokens:<n>` | `resident-work`, with `request_tokens` at `<n>` | `best` |

The last two forms pick no two workers: each compares every worker the filters keep.

## Requests sent since the last report

Grand Central counts each request its gateway sends a worker, until that worker's next report covers it.
The counts are `sent.requests` and `sent.tokens`, and `least-load` reads them too.

A send starts to count when the gateway sends the request.
It stops at the first of these:

- a load report of the worker sampled at or after the send; where the profile sets `sent_report_delay_ms`, the report must be sampled at least that long after it;
- the end of the profile's `sent_ttl_ms`, where you set it;
- the worker leaving, joining again, being replaced, or changing its number of ranks.

A send does not stop counting when its request ends.
So where requests end sooner than reports come, the count still includes requests that have ended.
A shorter poll interval narrows that gap for HTTP workers.
`sent_ttl_ms` bounds it for both transports.

The standalone service narrows a second gap for `least-load`: a request that has ended, and that the worker's last report still counts as running.
`least-load` takes such a request out of that running count, on `single` workers and on `decode` workers it prices by their counts.
The gateway's own engine does not do this.

Two profile fields tune the count:

| Field | What it does |
|---|---|
| `sent_ttl_ms` | The longest a send counts, in milliseconds. |
| `sent_report_delay_ms` | How long after a send a report must be sampled to end its count. |

A profile may set them only if one of its stages reads the count.
Of the built-in stages, those are `least-load`, `least-cost` with a `sent.` term, and a `has-room` rule with a `sent.` term.
[The tally of sends](policy-spec.md#the-tally-of-sends), the policy spec's part on this count, has the rest: a pair's decode, and the bounds of the count.

## Keep workers from overfilling

The `has-room` filter with a rule keeps only workers whose load is under a capacity you set.
This spec adds one to the filters of the `least_load` preset, in a profile named `default`.
It writes no binding: one profile with no bindings takes every request that one worker answers alone, as [Bindings](write-a-spec.md#bindings) says.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter:
      - healthy
      - not-overloaded
      - has-room:
          used: { load.resident_tokens: 1, sent.tokens: 1, request.prompt_tokens: 1 }
          capacity_per_worker: 200000
          headroom: 0.05
      - not-tried
    score: [least-load]
    pick: best
```

A worker has room when `used` is at most `(1 - headroom) × capacity_per_worker`.
`request.prompt_tokens` adds this request's own size.
A worker that lacks a named value has no room.
The filter is soft: where no worker has room, every worker stays, and nothing is refused.

## The overload check is separate

`not-overloaded` removes a worker that is over a load limit of its role, in the admission its binding names.
By default the gateway writes limits of 8 queued requests and 800 permille of active KV use.
The gateway drops worker thresholds on local registration and update.
The standalone service still judges a worker that no load limit covers by its registration's thresholds.
[Overload](policy-spec.md#overload) has the rules for each host.
