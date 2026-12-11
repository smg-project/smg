# Grand Central: design

How Grand Central is built: its parts, the data it reads and keeps, and what happens to a request.
It is written for a reader who knows the gateway and has not followed the work.
The README beside this folder is the user's first page (the gateway's three modes, how a decision works).
A policy document's fields stand on a page of their own, [`policy-spec.md`](policy-spec.md), and [`REFERENCE.md`](../REFERENCE.md) holds the rest of the guide.
This file is the design.

It describes the crate as it stands on main and what is planned.
It was read whole at commit `882be6f4f` (2026-11-22).
Four subjects were read again at commit `ce421ddd3` (2026-11-23): the gateway's option (sections 1 and 9), who sends a worker's data (4.3, 4.5, 10.1 and 10.2), the one engine (5.7) and a gateway under a controller (11).
Changes on main after those commits are not reflected here.
Every part has one of three marks:

- **[built]**: on main as described.

- **[partly]**: on main in part.
  The text says which part.

- **[planned]**: not on main.

Section 14 holds a table of the crate's parts, each with its mark and what it is missing.
Section 15 lists the decisions that are open, each with its options, their cost and one recommendation.
Section 16 is the order of work.
Section 17 points to the target design of the policy spec.

Paths without a crate name are under `crates/grand_central/src/`.

## Words used here

| Word | Meaning |
|---|---|
| worker | One inference engine endpoint that a request can be sent to. |
| worker list | The workers of one model that serve one role, in a fixed order. The gateway keeps its lists by role and protocol, and the controller by role alone. |
| classic | The gateway's routing policies of today (`--policy round_robin`, `cache_aware` and the others). |
| policy document | A YAML or JSON file that says how workers are chosen. The code calls it a policy spec (`PolicySpec`, `--policy-spec FILE`). Section 3. |
| profile | One way to choose: filters, then scorers, then one picker. |
| stage | A filter, a scorer or a picker. |
| binding | A rule of the document: which requests use which profile. Section 17 plans that it names each thing that serves them. |
| engine | The code that takes a document, a request and a worker list and answers with a decision. |
| host | A program that embeds the engine: the gateway, or the controller. |
| controller | The standalone service built from this crate. Gateways can ask it over gRPC. |
| decision | The engine's answer: a pick (up to four targets, best first) or a refusal with a reason. A target is one worker, or a pair's two. |
| lease | The engine's note that a decision's request is on its way. It ends when the request ends. |
| prefill, decode, encode | The roles of workers that serve one request in stages. |
| single request, pair, encode request | The three shapes of a request. One worker serves a single request. A prefill worker and a decode worker serve a pair. An encode request is a pair that also carries items for encode workers. |
| routing key | A value read from a request by the spec's `view.routing_key`, or by a binding's sessions rule where the view writes none. Policies use it to keep the requests of one key on one worker. |

[The glossary](glossary.md) holds the other words of the crate's pages, and the design's own under [In the design](glossary.md#in-the-design).

## 1. What it is

Grand Central chooses the worker that serves a request.

It is one crate, `smg-grand-central`.
Its core is the engine.
The same engine is meant to run in two places:

- inside the gateway process, in place of the classic policies;

- inside the controller, a standalone service that gateways ask over gRPC.

| Mode | Who decides | Who finds the workers and holds their data | Mark |
|---|---|---|---|
| Classic (the default) | the gateway's classic policies | the gateway | **[built]** |
| Engine in the gateway | the engine, inside the gateway | the gateway, in the same structures as classic | **[partly]** |
| Engine in a controller | the controller | the controller | **[partly]** |

Section 14 says what each of the two modes marked **[partly]** is missing.
On main the gateway calls the engine behind an option that is off by default (section 9).
It once called the engine through an earlier integration.
That integration was taken out first (stage 0 of section 16), so that the crate could be finished before the gateway depended on it.
The engine then came back as one change.

### The seven rules

Everything below follows from seven rules.

1. **The engine decides every request.**
   Where the engine is switched on, no request is handed to a classic policy and no classic policy object is built.

2. **One set of worker data in a process.**
   Workers, their health and their loads live in the worker crate's registry and load monitor.
   Cache records live in the kv-index crate's structures.
   The engine reads them in place.
   It keeps no second copy and runs no second discovery, probe or subscription.

3. **One engine.**
   The gateway and the controller run the same decision code over the same kinds of data.

4. **The host side is small.**
   A host builds the engine at start, calls it at one place for each request and tells it what became of the request.
   A host has no policy logic: it never asks which policy is running.

5. **Switched off, it costs a test.**
   With the option off no engine is built and classic's own selection decides.
   A request then pays two things: the test of the option where it is placed, and what the four placement functions (section 9.1) and the load guard cost for carrying an answer of either side.
   That cost is counted for each policy in the gateway's decision bench and shown on the page of each change to those functions (section 13.2).

6. **Classic is the reference.**
   Under the document that a set of routing flags means, the engine gives the answer the classic policy gives.
   A difference is a defect, or a decision written in section 15.

7. **The crate first.**
   A behaviour is built and proven inside the crate, against classic's recorded answers (the sheets of section 13.1) and at classic's speed, before any host code is written for it.

## 2. The parts

```text
                     policy document (YAML or JSON, with a generation number)
                                      |
  +-----------------------------------v-----------------------------------+
  |  smg-grand-central                                                    |
  |                                                                       |
  |   document:   bindings  ->  plan  ->  profile                         |
  |                                        filters -> scorers -> picker   |
  |   engine:     one decision, one lease, the lease's events             |
  |   state:      what each policy remembers between decisions            |
  |               (rotation, hash ring, sessions, sent prefixes)          |
  |   controller: the gRPC service, election, replication  (a feature)    |
  +--------^-------------------------^------------------------^-----------+
           | read in place           | read in place          | read in place
  +--------+----------+   +----------+----------+   +---------+----------+
  |  smg-worker       |   |  smg-worker         |   |  kv-index          |
  |  worker registry  |   |  load monitor       |   |  cache records     |
  |  worker objects   |   |  load snapshot      |   |  (events, trees)   |
  +--------^----------+   +----------^----------+   +---------^----------+
           | filled by               | filled by              | filled by
     discovery, registration,   the workers' load       the workers' cache
     health checks              reports                 events
```

There are two hosts:

- **the gateway**: it already owns a worker registry, a load monitor and the cache records, because its classic policies use them.
  It hands the same objects to the engine.

- **the controller**: it owns a registry, a load monitor and cache records of its own, fills them itself and answers gateways over gRPC.

Dependencies point one way.
The crate depends on `smg-worker` and `kv-index`.
It does not depend on the gateway.

### The crate today, by size

Moved to [`design-status.md`](design-status.md#the-crate-today-by-size).

## 3. The policy document **[partly]**

Moved to [`design-document.md`](design-document.md#3-the-policy-document-partly).

## 4. The data the engine reads

Moved to [`design-worker-data.md`](design-worker-data.md#4-the-data-the-engine-reads).

## 5. The engine

Moved to [`design-engine.md`](design-engine.md#5-the-engine).

## 6. The lease and its events **[built]**

Moved to [`design-lease-and-policies.md`](design-lease-and-policies.md#6-the-lease-and-its-events-built).

## 7. The ten built-in policies **[built]**

Moved to [`design-lease-and-policies.md`](design-lease-and-policies.md#7-the-ten-built-in-policies-built).

## 8. What a host does

Moved to [`design-hosts.md`](design-hosts.md#8-what-a-host-does).

## 9. The gateway as a host **[partly]**

Moved to [`design-gateway.md`](design-gateway.md#9-the-gateway-as-a-host-partly).

## 10. The controller **[partly]**

Moved to [`design-controller.md`](design-controller.md#10-the-controller-partly).

## 11. A gateway under a controller **[partly]**

Moved to [`design-gateway.md`](design-gateway.md#11-a-gateway-under-a-controller-partly).

## 12. User stages **[partly]**

Moved to [`design-hosts.md`](design-hosts.md#12-user-stages-partly).

## 13. How it is proven

Moved to [`design-proof.md`](design-proof.md#13-how-it-is-proven).

## 14. Status

Moved to [`design-status.md`](design-status.md#14-status).

## 15. Decisions

Moved to [`design-decisions.md`](design-decisions.md#15-decisions).

## 16. The order of work

Moved to [`design-status.md`](design-status.md#16-the-order-of-work).

## 17. The target design of the policy spec **[partly]**

The next shape of the policy document stands on [`design-target-spec.md`](design-target-spec.md), and [`full-spec.md`](full-spec.md) shows that document whole, in one file.
Main now uses one `profile` key, holds workers to the binding's `labels` and requires each tenant a binding or canary names to be listed.
In short:

- One filter, `has-capacity`, asks whether a worker is overloaded, and it reads load limits.

- A load limit is a limit for one worker and a list of metrics, written by role.
  It has one test: each worker by itself.

- A scheduler holds requests in up to eight queues, each of one priority value.
  What a document writes is enforced: the key `mode` goes.

- A rate limit is each tenant's own budget.

- One table under `view` says how a request's priority is read.

- A block `refusal` states the status and the headers of a refusal, at each place that refuses.

- A binding says who and what: which requests, and the plan, the profile, the admission and the sticky rule that serve them, each by its name.

- The routing key stands once, under `view`, and the sticky rules stand in a block of their own.

- Under a document the gateway's own prefill admission and decode admission do not apply.

That design breaks the document's format, and no layer reads the old layout.
Until it is built, the other sections of this design state the document as main reads it.
Four pages say at their top which of their parts it turns: [`design-document.md`](design-document.md), [`admission.md`](admission.md), [`admission-spec.md`](admission-spec.md) and [`rate-limit.md`](rate-limit.md).
