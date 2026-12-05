# Route by load

<!-- documents: 2 -->

This page is for an operator who wants requests to go to the least busy worker.
It shows which numbers Grand Central knows about each worker, and which scorers and pickers turn them into a choice.
It also covers the counting of requests sent since a worker last reported, which decides how fresh the choice is.
[The stages page](stages.md) has every stage's full rules.

## A worked example

This profile prices each worker by its queue, and counts requests just sent like queued ones:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - least-cost:
          terms: { load.queued: 11, sent.requests: 11 }
          unreported: missing-as-zero
    pick: best
```

Take two workers when a request arrives:

| Worker | Queued in its last report | Sent since that report | Cost |
|---|---|---|---|
| A | 2 | 2 | 11 × 2 + 11 × 2 = 44 |
| B | 3 | 0 | 11 × 3 = 33 |

B has the lowest cost, so it scores 1, and `best` picks it.
A looked less busy in its report, but two requests went to it since.
So a report alone is old news; the requests sent since it make the choice fresh.

## Where the numbers come from

Grand Central reads three kinds of number about a worker:

| Kind | Names in a spec | Where it comes from |
|---|---|---|
| The worker's load report | `load.running`, `load.queued`, `load.waiting_uncached_tokens`, `load.kv_usage_permille`, `load.active_kv_permille`, `load.resident_tokens` | Polled from the worker, or pushed on its stream. |
| Requests sent since that report | `sent.requests`, `sent.tokens` | Counted by Grand Central as its gateway sends. |
| Requests in flight | `candidate.in_flight` | Counted by the gateway. |

The gateway polls each worker's load every 10 seconds by default; `--load-monitor-interval` sets it in seconds, and `--load-monitor-interval-ms` in milliseconds, 100 at the least.
`load.resident_tokens` is there only when the worker's report counts it.

A spec can also declare named values of its own under `signals`, and read each as `signal.<name>`:

| Field | What it holds | Default |
|---|---|---|
| `unit` | The unit the worker's report must state, compared byte for byte. | Required |
| `max_age_ms` | The oldest value that still counts. | No limit |
| `across_ranks` | How a worker of several ranks makes one value: `sum`, `max`, `min` or `mean`. | `sum` |

A spec may declare up to 64 signals.
[Signals](policy-spec.md#signals) has the rules for a name and a unit.
No page of the crate says yet how a worker puts a named value in its report.

### Old reports

Set `view.max_report_age_ms` to stop counting reports older than that many milliseconds.
A report exactly at the limit still counts.
For an older report, `least-load`, `resident-work`, `least-cost` and a `has-room` rule each treat the worker as unreported.
The overload check can still use an older report.
[The age of a load report](policy-spec.md#the-age-of-a-load-report) names every reader.

## Choose a scorer

| Scorer | What it favours | Parameters besides `weight` |
|---|---|---|
| `least-load` | The shortest estimated wait. | `kv_pressure_weight`, `mean_prefill_tokens`, `default_throughput` |
| `least-requests` | The fewest requests in flight. | none |
| `resident-work` | The least work held: resident context and requests. | `request_tokens`, required |
| `least-cost` | The lowest sum of the terms you name. | `terms`, `margin`, `unreported` |

**`least-load`** estimates the wait from queued and running work, the drain rate and KV pressure.
With no reports, it uses the counts of requests in flight.
A send that states no size counts as `mean_prefill_tokens`.

| Parameter | Default |
|---|---|
| `kv_pressure_weight` | 0.15 |
| `mean_prefill_tokens` | 1024 |
| `default_throughput` | 2000 tokens a second, used when no worker reports a live rate |

**`resident-work`** adds `request_tokens` for each request, and uses counts in flight when no report counts resident tokens.

**`least-cost`** adds each named value times its coefficient.
A coefficient may be negative, but not zero.
`margin` says how far above the lowest cost a worker still scores 1; it is zero by default.
A bare number is in cost units, and a map adds its `absolute` part to its `relative` part, a share of the lowest cost's magnitude.
`unreported` is required when a term reads a report or a signal:

- `missing-as-zero` adds the values a worker does report, and its sends.
- `{ over-least: { request_cost: 13 } }` prices a worker with a missing value at 13 for each request in flight, above the cheapest reported worker.

## Choose a picker

| Picker | How it picks |
|---|---|
| `best` | The highest score; a seeded draw breaks a tie. |
| `power-of-two` | Draws two workers, then takes the better score. Needs a scorer. |
| `count-first` | The fewest requests in flight, then the highest score. |
| `power-of-two-count-first` | Draws two workers, then takes the one with fewer requests in flight. Needs a scorer. |

The `power_of_two` preset uses `least-load` with `power-of-two`, the gateway's `--policy power_of_two`.
The gateway's `--power-of-two-load-metric` can set another [form of the preset](presets.md#the-forms-of-power_of_two): `requests` picks with `power-of-two-count-first`, `least_requests` with `count-first`, and `resident_tokens:<n>` uses `resident-work` with `best`.
The `least_load` preset uses `least-load` with `best`.

## Requests sent since the last report

Grand Central counts each request its gateway sends a worker, until that worker's next report covers it.
The counts are `sent.requests` and `sent.tokens`, and `least-load` reads them too.

A send starts to count when the gateway sends the request.
It stops at the first of these:

- a load report of the worker sampled at or after the send;
- the end of the profile's `sent_ttl_ms`, where you set it;
- the worker leaving, joining again, being replaced, or changing its number of ranks.

A send does not stop counting when its request ends.
So where requests end sooner than reports come, the count still holds requests that have ended.
A shorter load monitor interval narrows that gap, and `sent_ttl_ms` bounds it.

Two profile fields tune the count:

| Field | What it does |
|---|---|
| `sent_ttl_ms` | The longest a send counts, in milliseconds. |
| `sent_report_delay_ms` | How long after a send a report must be sampled to end its count. |

A profile may set them only if one of its stages reads the count.
Of the built-in stages, those are `least-load`, `least-cost` with a `sent.` term, and a `has-room` rule with a `sent.` term.
[The tally of sends](policy-spec.md#the-tally-of-sends) has the rest: a pair's decode, and the bounds of the count.

## Keep workers from overfilling

The `has-room` filter with a rule keeps only workers whose load is under a capacity you set.
This spec adds one to the `least_load` preset's profile:

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter:
      - healthy
      - not-overloaded
      - has-room:
          used: { load.resident_tokens: 1, sent.tokens: 1, request.prompt_tokens: 1 }
          capacity: 200000
          headroom: 0.05
      - not-tried
    score: [least-load]
    pick: best
```

A worker has room when `used` is at most `(1 - headroom) × capacity`.
`request.prompt_tokens` adds this request's own size.
A worker that lacks a named value has no room.
The filter is soft: where no worker has room, every worker stays, and nothing is refused.

## The overload check is separate

`not-overloaded` removes a worker at 8 queued requests or 0.8 active KV usage, unless its registration or its host sets other thresholds.
No spec can set those thresholds.
A binding's `overload` block only switches the host's default thresholds on or off, and says whether to refuse when every worker is overloaded.
A worker's own thresholds stay on either way.
[Overload](policy-spec.md#overload) has the rules for each host.
