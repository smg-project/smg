# How a decision works

This page explains how Grand Central chooses a worker for one request, and what it answers when it cannot.
Read it before you write a policy spec of your own.
It starts with one real decision from [Try it in five minutes](try-it.md), then names each step.

## One decision, step by step

In the last step of the try-it page, a request for `mock-model` came in with the header `x-smg-routing-key: alice`.
The spec had one binding and one profile, and the gateway had two workers, on ports 39411 and 39412.
Here is what happened to that request:

| Step | What Grand Central did | Result |
|---|---|---|
| Binding | Read the bindings in order; the first one takes every model (`'*'`). | Profile `round_robin`, plan `single`. |
| Filters | Ran `healthy`, `not-overloaded` and `not-tried` over both workers. | Both workers stay. |
| Scorer | `consistent-hash` rated each worker by the key `alice`. | 39411 scored 1.0, 39412 scored 0.75. |
| Picker | `best` chose the highest score. | 39411 first, and 39412 as its alternate, in case 39411 cannot take the request. |
| Outcome | A pick. | The request went to 39411. |

That request's *decision record* is what Grand Central kept of the decision, read at `/policy/explain/{id}`.
It shows each of these results: the two scores under `top`, the two workers under `targets`, and the names of the profile's stages.
So this is the model to keep in mind: a binding chooses a profile, and the profile filters, scores and picks.
The rest of the page names each step and its rules.

## The steps in order

### 1. A binding chooses the profile

A *binding* is a rule that says which requests use which profile.
Grand Central reads the bindings in order, and the first one that matches decides.
A binding can match on the model, the prompt's size, its estimated uncached tokens, a header, the tenant and the priority after the tenant's cap.
A single request passes over a binding of `pd-pair` or `epd`.

A request that no binding takes is refused.
A spec with one profile and no bindings sends every request that one worker answers alone to that profile, whatever its model.

### 2. Rate limits, where the binding names an admission

An *admission* is a named block of the spec that a binding can point to.
It can hold rate limits, a hold, or both.
Rate limits are checked first, and once: the first time a worker is sought for the request, and not at the gateway's own retry of it.
A request over an enforced limit is refused at once, with a retry hint.

### 3. The hold, where the admission has one

A hold queues low-priority requests while the workers are too busy.
The admission's `load_limits` measure how busy they are.
Each request has a *priority band*, a number for how urgent it is.
A queue may hold the request if its range includes the [band after the tenant's cap](policy-spec.md#tenants).
A held request waits for its turn, then goes on to step 4 like any other.

The hold acts whenever a binding names an admission that writes a `scheduler`.
A gateway holds requests only with its priority scheduler (`--priority-scheduler-enabled`) off, and with it on the gateway refuses a written `scheduler`.
Under a standalone Grand Central service, which other pages call the *controller*, the service keeps the queue.
The request waits at its gateway, and the gateway asks the service again at the request's turn.
[Admissions](policy-spec.md#admissions) names every field, and what a gateway's start refuses.

### 4. The plan says how many workers to pick

The binding's *plan* says which kinds of worker one decision chooses:

| Plan | What one decision picks | The profiles the binding names |
|---|---|---|
| `single` (the default) | One worker, with alternates. | `profile` |
| `pd-pair` | A prefill worker and a decode worker that can pair. | `profile.prefill` and `profile.decode` |
| `epd` | A prefill-decode pair, then an encode worker for each encode item. | `profile.encode`, `profile.prefill` and `profile.decode` |

A *prefill* worker reads the prompt, and a *decode* worker writes the answer from it.
An *encode* worker turns an image or other media item into input for the prefill.
Each side of a plan runs a profile of its own.

### 5. The profile filters, scores and picks

A *profile* is one way to choose a worker, in three stages:

- **Filter.**
  Each filter removes workers that should not take the request.
  A *hard* filter may remove every worker.
  A *soft* filter is skipped when it would remove the last ones.
- **Score.**
  Each scorer rates the workers that are left, from 0 to 1.
  A profile may have no scorer.
- **Pick.**
  One picker chooses from the scores.
  A pick names the chosen worker and up to three alternates, best first.

Scorers can be weighted:

```text
score:
  - least-load: { weight: 3 }
  - least-requests
```

The combined score is the weighted average.
A scorer with no weight counts 1, so `least-load` counts for three quarters here.

The five built-in filters:

| Filter | Kind | It removes |
|---|---|---|
| `healthy` | Hard | Workers that are not ready, are draining, or have an open circuit breaker, among others. |
| `not-overloaded` | Hard | Workers over their overload thresholds. |
| `has-capacity` | Hard | Prefill workers at the gateway's limit of prefill requests in flight (`--prefill-max-inflight-requests-per-worker`). |
| `has-room` | Soft | Decode workers that cannot run one more request now, by the number they report they run at once, or workers with no room by a spec's rule. |
| `not-tried` | Soft | Workers an earlier attempt of this request already tried. |

A worker is *overloaded* when it reaches a load limit of its role.
From flags, vLLM, unknown, and mixed pairs default to 8 queued requests and 0.8 KV-cache use.
Plain workers and SGLang or TokenSpeed PD pools omit both until an overload flag asks for them.
A standalone controller keeps both defaults where enabled for the worker's role, and a registration can set others.

While a binding steers, [`session_key_keeps_overloaded_owner: true`](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto) lets a session stay on its overloaded ring owner even beside free workers.
A *circuit breaker* is a switch that repeated failures open on a worker, and `healthy` keeps that worker out while it is open.

## The three outcomes

Every decision ends in one of three outcomes:

| Outcome | What it means | What the gateway answers |
|---|---|---|
| A pick | A worker was chosen, with up to three alternates. | It sends the request to the chosen worker. |
| A refusal | No worker was chosen, and the answer names a reason. | An error status: see the list below. |
| A hold | The request waits in the admission's queue for its turn. | Nothing until the turn; 429 if the wait runs out. |

The docs and the metrics call a refusal a *shed*.
A refusal names its reason, and the stage or the check that stopped the decision.
Where the request had no worker to choose from, so that no stage removed one, that name is `none`.
A kept decision record shows both, as `reason` and `emptied_by` under `decision.shed`.
The gateway's answers:

- A request no worker can take answers 503 `no_available_workers`, with `Retry-After`.
- Where every usable worker is overloaded and `has-capacity` sets `refuse_when_all_overloaded: true`, the answer is the overload refusal: 503 `worker_overload_protection_shed`, with `Retry-After`.
  The binding's `overload.shed_when_all_vetoed: true` gives the same answer.
  With that setting on every binding, a request whose chosen worker became overloaded before the gateway sent it gets the same answer.
- A pair over gRPC gets the overload refusal too, whatever the binding sets, when its decode worker frees no room for the request in time.
- A full hold answers 429 `policy_hold_full`, as does a queue at its own `size`, and a wait that ran out answers 429 `policy_hold_timeout`.
  Both carry `Retry-After`.
- A request put out ahead of its first data frame re-queues on a `single` binding, over gRPC, unless it names its own `rid`.
  HTTP, `pd-pair`, `epd`, client-`rid`, refused put-back, and controllers answer 503 `policy_preempted`, with `X-SMG-Preempted: true` and `Retry-After: 1`.
- A request over a rate limit answers 429 `policy_rate_limit_exceeded`, with `Retry-After`.
  A request that asks more than its limit states gets no `Retry-After`: no retry helps it.
- A request that names a profile its binding cannot take answers 400 `unknown_policy_profile`.
- A request that no binding takes answers 501 `no_policy_plan_for_model`.
- At shutdown, every held request answers 503 `server_shutting_down`.

Some names a refusal can carry:

| Name | Why the request was refused |
|---|---|
| `binding` | No binding takes the request. |
| `binding-labels` | No worker carries the labels the binding asks for. |
| `target-worker` | The request named a worker by number, and that worker cannot take it. |
| `profile-override` | The request named a profile that its binding cannot take. |
| `admission` | The admission's hold is full, or the request's queue is at its own `size`. |
| `admission-limit` | The request is over a rate limit. |

When the profile itself removes every worker, the refusal as a rule names the filter that removed the last one.

## When the filters leave no worker

A `single` plan does not refuse at once when its filters leave no worker.
It runs the filters again, first ignoring the overload check.
Over the workers that pass then, the profile's own scorers and picker choose.
If that still leaves nobody, it runs them once more, and also lets in workers that only look unresponsive.
In that second fallback it prefers the worker with the fewest requests in flight.

Some workers stay out even then:

- A worker that is draining, not ready, or behind an open circuit breaker is never used.
- With a refusal set on `has-capacity` or the binding, overloaded workers stay out, and only the second fallback runs.
- A pair in process uses both fallbacks, on its prefill side and on its decode side.
- Encode workers use only the overload fallback.

## In remote mode

Under a standalone service (the controller), the service makes most decisions, by the same steps.
The gateway waits up to 5 ms by default for the service to answer.
Set `--grand-central-answer-wait-ms` on the gateway to choose a wait from 1 to 50 ms.
With no answer in time, the gateway decides by itself, under the spec the service sent it.

A held request waits at its gateway with a *ticket* from the service: its place in the queue.
At the ticket's turn the gateway asks the service again, and waits for that answer as long as the ticket has time left.
A request in a band that an enforced hold covers is not decided by its gateway when the first answer does not come in time.
The gateway holds it on a ticket of its own: it waits for an answer that is still due, or asks again where none is, until the ticket's wait ends.

## Terms on this page

| Term | Meaning |
|---|---|
| worker | One model server that can answer requests. |
| policy spec | The document of rules that Grand Central reads, written in YAML or JSON. |
| binding | A rule that says which requests use which profile; the first match decides. |
| plan | How many workers one decision picks: `single`, `pd-pair` or `epd`. |
| phase | One kind of worker in a plan: `single`, `prefill`, `decode` or `encode`. |
| profile | One way to choose: filters, then scorers, then one picker. |
| stage | One filter, scorer or picker. |
| hard filter | A filter that may remove every worker. |
| soft filter | A filter that is skipped when it would remove the last workers. |
| weight | How much one scorer counts against the others; 1 by default. |
| pick | The chosen worker, plus up to three alternates, best first. |
| refusal (shed) | The answer when no worker is chosen; it names a reason. |
| hold | An admission's queues, in which low-priority requests wait while workers are busy. |
| ticket | A held request's place in the queue. |
| turn | The moment a held request may go on to its profile. |
| priority band | The request's [priority after its tenant's cap](policy-spec.md#tenants), used to match a binding and choose a queue. |
| admission | A named block of the spec that holds rate limits, a hold, or both. |
| `load_limits` | An admission's load limits: each compares how busy each worker on one side of a plan is with that worker's capacity, which the spec states or the worker reports. |
| `rate_limits` | An admission's rate limits: budgets of requests or tokens a minute. |
| overload check | What keeps an overloaded worker out of a decision: the `not-overloaded` filter. Other pages call it the overload veto. |
| circuit breaker | A switch that repeated failures open on a worker; `healthy` then keeps that worker out. |
| fallback | Running the filters again with the overload check, then the liveness check, ignored. |
| decision record | What Grand Central kept of one decision, read at `/policy/explain/{id}`. |
| routing key | A value in the request, such as a header, that keeps related requests on one worker. |
| in process | Grand Central running inside the gateway's own program. |
| controller | The standalone Grand Central service that gateways ask for decisions; this page calls it the service. |
| remote mode | Gateways asking a standalone Grand Central service for most decisions. |
