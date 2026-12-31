# The admission step: the spec's words

Four sections of [the admission step's design](admission.md), on a page of their own: "this page" below names that design.

**The target design replaces words of this page, and it is built in part.**
[The target design of the policy spec](design-target-spec.md) states an admission's next shape, and [its table](design-target-spec.md#what-changes-against-main) lists each difference to main.
[The full spec in one file](full-spec.md) shows that shape whole.
A word that is built leaves the table below.
The design still turns these words of [The spec](#the-spec), which stand below as main has them:

| Here, as main has it | In the target design |
|---|---|
| Under `share: auto`, a gateway running its own spec counts Ready, non-terminating pods under `--router-selector`, otherwise live mesh members once per address. With neither, it finds its share from workers' load. | A gateway takes one part in as many as there are gateways. A number still states the part. |
| [Rate limits](rate-limit.md#the-spec) keep six amounts and their own `mode`. A named tenant may override any amount that its limit states; no-tenant requests and tenants past 65,536 each share one default-sized fallback budget. | Named tenants may override any of the six amounts. Requests with no tenant share one budget. |
| The two example specs | Their filter `not-overloaded` is main's. |

Each queue below reads the request's [priority after its tenant's cap](policy-spec.md#tenants).

## The spec

A spec lists its admissions at the top, by name, as it lists its profiles.
A binding names one: `admission: NAME`.
A name is written as a signal's name is, and a spec lists at most 16.
An admission's fields:

| Field | Meaning | Bounds | Default |
|---|---|---|---|
| `load_limits` | Each role has its own limits. Every binding that names this admission must serve those roles. | At least one limit per listed role, at most six in all. | None |
| `load_limits.<role>[].limit` | The most for one worker, in the units of `metrics`. | A number from 1e-12 to 1e12, `signal.<name>` (read from 1e-12 to 1e12), or `load.max_running` for the worker's own running window. A worker that states no window always has capacity. | Required |
| `load_limits.<role>[].metrics` | The worker values measured against the limit, summed as in `has-room`. | A list of one metric or more. One worker's sum reads at most 1e27, over every ceiling. | Required |
| `load_limits.<role>[].metrics[].name` | A `load.` or `sent.` name, `candidate.in_flight` (`single` or `prefill`), `sent.uncached_tokens`, `signal.<name>`, `request.prompt_tokens`, or `request.max_output_tokens`. | No other `candidate.` or `request.` name. No name twice in one load limit; request metrics need a worker metric or signal limit. | Required |
| `load_limits.<role>[].metrics[].multiplier` | What one unit of the value counts. | Above 0, at most 1e15. | 1 |
| `load_limits.<role>[].headroom_percent` | The percent of the limit kept free: what is left is the worker's ceiling. | A whole number from 0 to 99. | 0 |
| `load_limits.<role>[].reopen_at_percent` | The percent of its ceiling at which an overloaded worker has capacity again. | A whole number from 1 to 100. | 90 |
| `scheduler` | Queues for limits that count sends or requests in flight; always enforces when written. | Optional; when written, each non-`encode` role under `load_limits` needs a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`. | None |
| `scheduler.retry_after_s` | The range a refusal's retry hint is drawn from: `min` and `max`. | 1 to 65535 seconds, `min` at or under `max`. | Required |
| `scheduler.size` | The most tickets the scheduler holds in one host, over all its queues. | 1 to 65535. | The sum of the queues' sizes, 65535 at the most |
| `scheduler.queues` | A request's priority picks a queue with its own size and longest wait. [A scheduler by band](admission.md#a-scheduler-by-band) lists a queue's words. | 1 to 8. | Required |
| `scheduler.refusal` | Custom status and headers for requests refused by a full queue or queue timeout, locally and under a controller. | `status` 400 to 599; up to 64 lowercase non-reserved `headers`, 8192 bytes total; see [`refusal`](spec-field-reference.md#refusal). | Status 429 and no header |
| `share` | The part of each worker's ceiling one host may use, where several hosts decide alone. | Above 0, at most 1, or `auto`: one part of as many as the host counts, and the whole in a host that states no count. | `auto` |
| `rate_limits` | Each [limit](rate-limit.md#the-spec) gives each tenant a budget per minute. Set `shared: true` for one budget across the admission. | At most 4. | None |

**An admission states `load_limits`, `rate_limits` or both.**
The filter `has-capacity` checks each worker against every limit for its role, at every priority.
A limit with a `sent.` metric or `candidate.in_flight` also controls the queue, even if it reads a report too.
With only reports or signals, omit `scheduler`.

For example, a `single` limit of 3 on `load.queued` steers requests away from workers with three queued requests.
A failed HTTP poll keeps the last sample.
A withdrawn worker treats absent report metrics as zero: no report-only limit vetoes it until it reports again, while a limit with sends vetoes and holds it on its local sends wherever a ceiling is known.

**A binding's `admission` takes a name of that section, and an admission that a binding names is on.**
One that no binding names is checked for its shape and does nothing: no series, no judging and no cost.

The validator refuses a field out of its bounds by the field's path.
It also refuses these:

| Path | What is refused |
|---|---|
| `admissions.NAME.scheduler` | A written scheduler under a host whose catalog does not say that it holds requests. |
| `admissions.NAME.load_limits` | An unknown role, a seventh limit across roles, or a scheduler with no role naming a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`. |
| `admissions.NAME.load_limits.ROLE` | A role that lists no load limit, or under a scheduler a non-`encode` role whose limits name no `sent.` metric (or `candidate.in_flight` on `single` or `prefill`). |
| `admissions.NAME.load_limits.ROLE[N].metrics[M].name` | A name that the load limit states twice. |
| `admissions.NAME.scheduler` | A scheduler without load limits. |
| `admissions.NAME.scheduler.queues` | No queue, or more than eight queues. |
| `admissions.NAME.scheduler.queues[N].priority` | A priority that an earlier queue states, or no priority beside another queue. |
| `admissions.NAME.scheduler.size` | Left out where the queues' sizes sum over 65535. |
| `admissions.NAME.rate_limits[N].refusal`, `admissions.NAME.scheduler.refusal` | A `refusal` block in an active admission on a host that does not declare `answering_refusal_blocks`. A rate limit's block is named before the scheduler's. |
| The six words of the old layout | Each where it is written, in a text that names its new place: [the field reference](spec-field-reference.md#the-six-words-of-the-old-layout) lists them, and a seventh of a `has-room` rule. |
| `admissions.NAME` | An admission that is on with no load limit and no rate limit. |
| `admissions.NAME.rate_limits` | A fifth limit, and a limit of an admission that is on in a build that counts none: one without the `in-process` feature. |
| `admissions.NAME.rate_limits[N]` | A limit that states no amount. |
| `admissions.NAME.rate_limits[N].shared` | A per-tenant limit in an active admission on a host that cannot state tenants. |
| `admissions.NAME.scheduler.queues[N].order` | `tenant-fair` in an admission that is on, under a host that states no tenant. |
| `admissions.NAME.rate_limits[N].mode` | `enforce` in an admission that is on, where an amount of the limit or of an entry, times a `share` written as a number, is under 1. |
| `admissions.NAME.rate_limits[N].tenants` | An entry under `shared: true`, an entry `"*"`, a 65,537th entry, or an id that the top-level `tenants` does not list. |
| `admissions.NAME.rate_limits[N].tenants.ID` | An entry that states no amount. An amount of 0, or an amount that the limit leaves out, is refused at its own field. |
| `signals.NAME.max_age_ms` | Left unset while a load limit reads that signal. |
| `bindings[N].admission` | A name that the spec does not list. |
| `bindings[N].admission` | A load limit's role that the binding's plan does not have. |
| `admissions.NAME.load_limits.ROLE[N].metrics` | A `sent.` metric in a load limit of the `encode` role, in an admission that is on: no tally takes an encoder's send. |
| `bindings[N].admission`, the later binding's | A word of the three below that two bindings state apart. |

**One name is one hold, and its bindings agree.**
An admission keeps one cap in a host, and for each model one order and one reading of each worker.
A load limit's role is checked for each binding that names the admission.
Main holds the bindings that can take one pair's request to one plan, and under `pd-pair` to one `overload` block.
An admission adds three words of that kind, over the bindings that can take one model's requests:

- Those of one plan name one admission among them: each names it, or names none.
  Two names would keep two orders over one pool.
  The rule stands beside labels: two label sets of one model may share a worker, and the engine keeps one admission for a model's list.

- The bindings of one admission that take one model's requests state the same `labels`: they read the same workers.

- Where a non-`encode` load limit reads `sent.requests`, `sent.tokens` or `sent.uncached_tokens`, profiles on the same side use the same `sent_ttl_ms` and `sent_report_delay_ms`.

More notes:

- An admission that no binding names is checked for shape and does nothing.

- An admission with no load limit keeps no order: a binding that names it counts as naming none in the three words above.

- A load limit with a `sent.` metric makes the profiles of its role keep their tally of sends, as a `least-cost` with such a term does.

- The hold is the admission's.
  It stands for a canary's requests and for a request that names its profile.
  No request names an admission.

A host that links the library runs the two specs below, and so do an SMG gateway and the standalone service.
Every number in them is an example.
Each needs a host that says it holds requests.
Each writes only the words that it needs: [the policy spec](policy-spec.md#admissions) shows the block with every word.

**One pool.**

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

A request below band 0 waits when every worker reaches four queued requests, including sends since the report.
Higher bands skip the queue and still use the worker verdict.

**A prefill-decode pair that holds its low band.**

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

Below band 0, a request waits when every prefill worker reaches 200,000 prompt tokens, waiting or on their way, or when every decode worker reaches 750 per thousand active KV usage, counting each newly sent request as 10.
Higher bands skip the queue and still use both worker verdicts.

## Sends across a push

- **A push that changes a tally's `sent_report_delay_ms` keeps a load limit's earlier sends.**
  Where both specs state a load limit and neither tally has a time limit, the tally goes on in place.
  The load limit reads each earlier send there by the next delay, until that send ends.

- **So does a push that changes the delay beside a second load limit's tally.**
  Another load limit keeps the old settings on that tally, or two load limits take two new delays and the push leaves one tally behind.

- **One load limit then keeps the tally, and the other takes a copy of it** where no other tally is left: each send that stands, and each that ended.

- **The copy is told each later send and each end.**
  The old tally hands on those that a request still decided under the spec before tells it, so the load limit reads on across the push.

- **With no lease, a send's end is told only while the spec in force at that send stands.**
  Once a push has replaced that spec, its placement tells no end.
  The send then counts until a report states the work, or to its time limit.

- **A raised delay finds sends already let go.**
  Each read ahead of the push let sends go by the old delay, and a decision still running under the spec before still does.
  The tally that goes on keeps none of them, and neither does a copy.

- **The load limit reads low by those sends**, so a worker can take as many requests past its ceiling.
  They were made between a report's sample less the new delay and that sample less the old one.

- **The low read lasts until they end**, or to a report sampled at least the difference in delays later.
  A lowered delay opens nothing.

- **A push can leave two tallies with no time limit behind.**
  The load limit's tally then goes on with the one that the load limit read.

- **A load limit that cannot keep the tally it read goes on with the first one left**, in the order of the spec before.
  That may be another profile's, and the old delay is then that tally's.

- **Where another tally keeps the old settings and no load limit reads it**, the load limit's tally still goes on in place.
  The push then builds every profile that reads the other tally anew, though nothing of it changed.

- **Those profiles' stages lose what they hold**, and read a copy of the earlier sends whole.
  A load limit that a later push states on that copy reads low by each of those sends, until it ends or to its worker's next report.

- **Five stock stages hold something of their own.**
  `bucket` loses its split of sizes and its bookings, `round-robin` its turns among the workers that pass, and `warmup-slice` its counts.
  `resident-work` loses its own count of sends, and `consistent-hash` forgets which workers left a moment ago.

- **Each learns again as requests come.**
  `bucket` learns its sizes again within one `adjust_interval_s`, and `resident-work` reads a worker low until that worker's next report.
  Who holds a prompt, the record of sent prompts and the session pins are the engine's, and stand.

- **A push can still start a load limit with no send.**
  The spec before stated no load limit: a first load limit, or a load limit stated again behind a spec with none.
  Or it was a spec of draws of two under report-only load limits, as below.
  Or the push lifts the tally's `sent_ttl_ms`.

- **A spec of draws of two under report-only load limits ends no send.**
  A request placed in the gateway's own process then takes no lease.
  Every profile picks by `power-of-two` or `power-of-two-count-first`, and every binding places single requests.
  No binding names a compare profile, no rate limit counts tokens, and no decision is sampled.
  No sessions rule or stage takes a lease's events.

- **Such a spec draws two workers while none is over a limit**, in the gateway's own process.
  Its admission states no rate limit and no `request.` metric.
  No binding names a label or a canary, and each profile is like the `power_of_two` preset's ([policy-spec.md](policy-spec.md) says which are).
  While the verdicts refuse one worker of the model, for a limit or for want of a first judgment, each request takes the decision that any other spec's takes, which reads them.

- **A controller ends no send under such a spec either**, though it files a lease for each pick.
  What it saves is the telling of the end.

- **A first `sent.` load limit starts from zero behind such a spec**, on both hosts.
  It counts no request in flight at the push, so a worker can go over it until those requests end.

- **A load limit that a push states anew beside load limits that stood** reads a tally that stood, with its sends.
  It is new under another admission's name, under another role, or with its first `sent.` metric.
  Behind the draws of two above it starts with no send.

- **Such a load limit can start with no send too.**
  It does where no tally of the spec before stands under its `sent_ttl_ms` and `sent_report_delay_ms`, and the push leaves none with no time limit behind.
  A profile's second count, under `spill.uncached_credit`, is no such tally.

- **Such a load limit reads low by each send made ahead of the push**, until that send ends or to its worker's next report.
  That report is sampled at least `sent_report_delay_ms` behind the oldest of them.
  Until then a worker can fill to its ceiling beside them.

- **Nobody knows which of those sends ended**: no end is told under no load limit or a time limit, and none reaches the load limit's copy.
  Kept, a send whose end was missed would count until a report, or for good with none.
  The low read ends with each send.

- **From that report on**, each earlier send that it does not state counts again, past its own end, until a later report states it.

- **A send decided ahead of such a push and sent behind it** reads as ended from its send on, where it holds a lease.
  With no lease it counts from its send to its request's end, as a send decided behind the push does.

- **The count that `sent.uncached_tokens` reads goes on across a push under its own settings alone**: its floor, its delay and its time limit.
  It credits a send's remainder, so no tally of whole sends goes on in its place.

- **At any other push that metric starts with no send**, under no time limit.
  The items above on a load limit that starts so hold for it.

- **Under `sent_ttl_ms` a push leaves a load limit's sends as they stand.**
  Such a tally takes no end, and reads none of its sends as ended at a push.
  A send told across the end of a push that changes its settings misses it.
  A send is told across a push's end where its request is still decided under the spec before, from the push's last step on.

- **Under `sent_ttl_ms` the metric reads a copy at a push that leaves no count under its settings.**
  Each send stands there at the size that the fullest tally gave it, to the time limit.
  That is its whole prompt where that tally counts whole: the metric then reads high.

- **Two rarer sends count on too.**
  One is decided ahead of a membership change that names its worker and sent behind it: a leave and return, or a resize.
  The other is told through a spec with a `sent.` load limit while two pushes replace that spec.
  The first of them states a spec that ends no send, and the second states a `sent.` load limit again.

- **Each of those two stands** until its worker's next report, or its next membership change.

## Two labelled pools

**A note of fit, not a design: what a spec states of two pools of one model today, and what it cannot.**

What a spec states today:

- Two bindings of one model each hold their requests to labelled workers, by `labels`.

- A match between them reads the whole prompt's size, a header, a tenant or a band.
  With this page it reads the estimated uncached tokens too.

- A filter bounds one worker: `has-room` with a rule, which is soft.
  Where no worker has room, every worker stands.

- An admission can apply load limits to one of the two pools.
  Main refuses a second admission among a model's bindings of one plan, and one admission over two label sets.

What it cannot state:

- A load limit on each of the two pools.
  So a match between them runs with a hold on one pool at most: it is the first thing that a later page must lift.

- A second pool for a request that its first has no capacity for.
  The first binding that takes a request decides it, and no later one is read.

- A share of an idle pool lent to another kind of request.

- A bound on one kind of request in a pool: a load limit counts every send to its workers.

That is a choice between bindings and not a size, so it is a later page's.
This page gives it its unit: a request's estimated uncached tokens.

## A word for lines

**`lines` became `load_limits` and `limits` became `rate_limits`, in one piece, ahead of any release.**
Built: the two keys, with the series, their labels and the public names, as far as [Build order](admission.md#build-order) says.
"Line" named no pool, no load and no number.
No release held either old word, and the wire carries neither.

| Candidate | The entry, in prose | For it | Against it |
|---|---|---|---|
| `load_limits` | A load limit. | It says what it bounds: the load that a pool carries now. `load.` is already the crate's word for what a worker reports. | `limits` needs a new word beside it. |
| `watermarks` | A watermark. | It suits `reopen_at_percent`, which sets a lower mark. | It names a level and not a rule. An entry also bounds a sum for one role. |
| `pool_caps` | A pool cap. | It names the pool. | A cap reads as a count of requests. An entry bounds a sum of reported values. |

- **Why not `pressure`.**
  The word names a condition and not a rule, and it has no unit.
  An entry states how much load is too much, in the units of `load.` and `sent.`.

- **The entry's own number.**
  A line had a limit: what each worker could hold less the room kept free, summed over its pool.
  A load limit's number is each worker's *ceiling*, so no sentence reads "a load limit's limit".

- **`limits` beside it.**
  A bare `limits` beside `load_limits` reads as the general word.
  `rate_limits` says what it is, as its page's title and the gateway's answer code already do.

- **The kept shed name `admission-limit` stays.**
  A client's door reads it as a value, and an older door reads any other name as `controller`.

What each rename touched on main, by a count of every place when this section was written:

| Kind | `lines` | `limits` |
|---|---|---|
| The spec's key, and its schema file | 1 field and 3 rows | 1 field and 5 rows |
| The refusal paths, and the refusal texts that say the word | 4 and 21 | 5 and 15 |
| The series, and their label | 2 series, and the label `line` | 2 series, and the label `limit` |
| The crate's public names | 3 names and 1 field | 3 names |
| The log events | 4 | 3 |
| The names inside the crate | About 225 places of 22 names | None must move: about 390 places of 29 names say `limit`, which the new word keeps |
| The key in a spec's own text, in the cases and on the pages | 49 | 52 |
| The pages | About 220 places of the word: 137 on this page, and 86 on ten others beside a word of the step | 27 places of the key: "a limit" stays |

- The piece is a marked break of main.
  A spec that writes an old key is refused by a text that names the new one.

- A dashboard that reads the four series reads four new names.

- A host that links the library and writes one of those public names does not build until it takes the new one.

- No field of the wire moves, and no protocol number.
  A pushed spec carries its keys as text, so a gateway of the other build refuses a push that writes the other word.
