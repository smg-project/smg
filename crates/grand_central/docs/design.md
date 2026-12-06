# Grand Central: design

How Grand Central is built: its parts, the data it reads and keeps, and what happens to a request.
It is written for a reader who knows the gateway and has not followed the work.
The README beside this folder is the user's first page (the gateway's three modes, how a decision works).
A policy document's fields stand on a page of their own, `crates/grand_central/docs/policy-spec.md`, and `crates/grand_central/REFERENCE.md` holds the rest of the guide.
This file is the design.

It describes the crate as it stands on main and what is planned.
It was read whole at commit `882be6f4f` (2026-11-22).
Four subjects were read again at commit `ce421ddd3` (2026-11-23): the gateway's option (sections 1 and 9), who sends a worker's data (4.3, 4.5, 10.1 and 10.2), the one engine (5.7) and a gateway under a controller (11).
Every part has one of three marks:

- **[built]**: on main as described.

- **[partly]**: on main in part.
  The text says which part.

- **[planned]**: not on main.

Section 14 collects the marks in one table.
Section 15 lists the decisions that are open, each with its options, their cost and one recommendation.
Section 16 is the order of work.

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
| binding | A rule of the document: which requests use which profile. |
| engine | The code that takes a document, a request and a worker list and answers with a decision. |
| host | A program that embeds the engine: the gateway, or the controller. |
| controller | The standalone service built from this crate. Gateways can ask it over gRPC. |
| decision | The engine's answer: a pick (up to four targets, best first) or a refusal with a reason. A target is one worker, or a pair's two. |
| lease | The engine's note that a decision's request is on its way. It ends when the request ends. |
| prefill, decode, encode | The roles of workers that serve one request in stages. |
| single request, pair, encode request | The three shapes of a request. One worker serves a single request. A prefill worker and a decode worker serve a pair. An encode request is a pair that also carries items for encode workers. |
| routing key | A value read from a request, where its binding says. Policies use it to keep the requests of one key on one worker. |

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
   A request then pays two things: the test of the option where it is placed, and what the four placement functions and the load guard cost for carrying an answer of either side.
   That cost is counted for each policy in the gateway's decision bench and shown on the page of each change to those functions (section 13.2).

6. **Classic is the reference.**
   Under the document that a set of routing flags means, the engine gives the answer the classic policy gives.
   A difference is a defect, or a decision written in section 15.

7. **The crate first.**
   A behaviour is built and proven inside the crate, against classic's recorded answers and at classic's speed, before any host code is written for it.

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

A snapshot: the lines of each folder under `src/`, tests included, counted at commit `4ac871fd1`.
Later changes do not update these counts.

| Folder | Lines | Files | What it holds |
|---|---|---|---|
| `document/` | 21,614 | 15 | The policy document: its types, validation, the presets of the ten policy names, the conversion from routing settings, apply and roll back. |
| `engine/` | 80,067 | 67 | The engine, the profile runner (`framework.rs`, 20,369 lines), the request and worker types. |
| `policies/` | 12,568 | 12 | One file for each built-in policy. |
| `stages/` | 10,365 | 8 | The built-in filters, scorers and pickers and their table. |
| `tracking/` | 10,075 | 12 | The lease, its guard, the placement, the dispatch credit, the record of sent prefixes. |
| `store/` | 29,896 | 28 | The controller's in-memory store: worker records, leases. Its cache-event tables, counted here, have moved to the worker host since. Its load rows, counted here, have left since. |
| `service/` | 80,546 | 59 | The controller: the gRPC service, election, replication, discovery. |
| `worker_host/` | 18,895 | 19 | What lets a controller hold worker objects of the worker crate. |
| `load/` | 5,842 | 10 | A worker's load report as a stage reads it. The controller's own load poller, counted here, has left since. |
| `plugins/` | 16,296 | 21 | Runtimes for user stages in WebAssembly and over gRPC. |
| other | 498 | 4 | `lib.rs`, the binary's `main`, two small files. |
| **Total** | **286,662** | **255** | |

The engine (section 5.7) is `engine/in_process.rs` and the folder beside it: 33,581 lines with their tests.
The record writer and its tests are 3,354 more.

## 3. The policy document **[built]**

Moved to [`design-document.md`](design-document.md#3-the-policy-document-built).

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

| Part | Mark | What is missing |
|---|---|---|
| The policy document: profiles, bindings by model and phase, plans, a binding's shed word and its refusal of an overload number, routing key, sessions | **[built]** | |
| A binding's overload switch (`overload.enabled`) under worker objects | **[built]** | |
| Bindings by a fact of the request: its prompt size, its estimated uncached tokens, tenant, priority or a header (`match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority`, `match.header`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| A binding that holds its workers to labels (`match.labels`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| A session id issued by the engine (`issue_session_id`) | **[built]** | [below](#what-is-missing-part-by-part) |
| `canary` | **[partly]** | [below](#what-is-missing-part-by-part) |
| An `admission` switched on | **[partly]** | [below](#what-is-missing-part-by-part) |
| A request that names its profile (`override: allowed`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| `shadow`, `explain.sample` | **[partly]** | [below](#what-is-missing-part-by-part) |
| The ten presets and the conversion from routing settings | **[built]** | |
| A worker's `policy` label names its model's policy | **[partly]** | [below](#what-is-missing-part-by-part) |
| The stage interfaces and a builder's own stages | **[built]** | |
| The engine over worker lists (`InProcess`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| `round_robin`, `random`, `passthrough`, `least_load`, `power_of_two` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `cache_aware` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `consistent_hashing`, `prefix_hash` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `manual` and sticky sessions on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| `bucket` on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| Prefill-decode pairs on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| Encode-prefill-decode on that engine | **[partly]** | [below](#what-is-missing-part-by-part) |
| The lease and its events; the guard | **[built]** | |
| The host contract of section 8.2 (`place`, `Placement`) | **[partly]** | [below](#what-is-missing-part-by-part) |
| The crate's bench of the kept engine | **[built]** | |
| The gateway as a host | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller: service, election, replication, document apply and roll back | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller on the one engine and the worker crate's structures | **[partly]** | [below](#what-is-missing-part-by-part) |
| The controller finding its own workers | **[partly]** | [below](#what-is-missing-part-by-part) |
| A gateway under a controller | **[partly]** | [below](#what-is-missing-part-by-part) |
| User stages in WebAssembly and over gRPC | **[partly]** | [below](#what-is-missing-part-by-part) |

### What is missing, part by part

- Bindings by a fact of the request: its prompt size, its estimated uncached tokens, tenant, priority or a header (`match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority`, `match.header`): built where no second profile that reads a ring stands unnamed by every binding and by every request, no shadow names a profile that reads who holds a prompt, no routing key names a target source, and the profiles that read who holds a prompt for one model's requests are named the same rows, or read rows of their own in a host that asks by the placing calls (`StageRegistry::asking_by_placing_calls`), which keeps a table of holders for each;
  two bindings one model's requests can take may read a hash ring by two rules, a prompt's heads at two depths or its heads beside the routing key, and so may a binding's shadow and a profile a request names, under a host whose requests are stated the places of their own binding's profile: one that lends no ring, one that asks by the placing calls, as an SMG gateway does, and a controller, whose frame states one list by the profile that decides its request;
  what makes such a request asks its places on a lent ring of the request's own binding, a gateway keeps a frame's places by the profile that decides its request, a controller reads them by that profile too, and a shadow of another rule than its live profile is lent no ring;
  a frame states the one list that the deciding profile's word reads, the routing key's own place or the places of the prompt's heads: that profile is the request's own binding's, or the one the request names;
  under a binding whose own profile places a routing key by its own text a named request's frame states that key's place alone, and the controller's own ring places a prompt named to `prefix_hash` there;
  under a host that lends its ring and makes its own requests the profiles one model's requests can be decided or asked by read a hash ring by one rule, and in every host so do the two sides of one `pd-pair` or `epd` binding and a canary beside its binding's own profile;
  a match by the estimate (`match.uncached_tokens`) is built on a binding of any plan, in a host that asks by the placing calls, off the model's index of cache events alone, a pair's and an encode request's over the prefill list, whose decode decided again states the count of the request's first call, beside an admission that holds requests too, whose ticket keeps the depth a request's estimate read to its turn, and beside `override: allowed`, where the lookup of the binding that takes a named request takes its one estimate, and is refused through a served controller, whose frames carry no estimate;
  built under the `pd-pair` plan and the `epd` plan too, by any other of those fields in a host's own process and through a served controller, where the bindings one model's requests can take state one plan and one overload block, no side of the plan reads who holds a prompt, and a side reads a hash ring only where its binding names no canary;
  two bindings of either plan may name a decode profile each, beside a canary too, two `epd` bindings may name an encode profile each, and a binding of either plan may say `override: allowed`, a `pd-pair` binding beside a pair's canary too;
  two bindings of either plan may list labels of their own: each of a pair's decisions holds its sides to the labels of its request's own binding, and an encode request's holds its three lists to them;
  a `pd-pair` binding's `canary` stands there, and the canaries of those bindings may name a decode profile each: a later decode of a canary's pair runs the canary's of the binding its own call's request finds;
  a `pd-pair` binding's shadow and an `epd` binding's stand there by side, in a host's own process and through a served controller, where no side's shadow reads who holds a prompt or a hash ring: each of a pair's decisions, an encode request's too, asks the shadows of its request's own binding;
  not built: a `canary` on an `epd` binding there;
  a document that states such a field beside one of those is refused as not in this build, by the path of what stands beside it;
  a sessions rule stands beside such a field on a binding of one profile, on one of the `pd-pair` plan and on one of the `epd` plan;
  over a catalog that says its host keys a request by the request's own binding (`StageRegistry::keying_by_binding`) the bindings one request can be taken by may name two keys, and a binding of any plan may state a routing key, where the key is read off the binding that takes the request, and a decode decided after its prefill and an encode request's pass find that binding too;
  over any other catalog they name one key, which the read by the model answers (`AppliedSpec::key_sources_for`), two of them that name two keys are refused by the later binding's `sessions` path, with the earlier binding's place, and a routing key by its own path;
  a shadow stands there on a binding of one profile, under every catalog, and decides behind the binding the request's decision finds;
  the gateway says the word in the sum of the placing calls (`StageRegistry::asking_by_placing_calls`), and the stock controller says it by its clients' word: a decision takes the key a client's frame states, and a client that reads a key's sources by the model states none for a model whose bindings name two keys and whose first binding asks such a fact, so no request of that model is pinned;
  `match.tenant` and `match.priority` are taken over a catalog that says its host states the fact: the stock controller says both, over what each client's frame states, and the gateway says the tenant and the band, with its priority scheduler on or off, of a single request, of a pair and of an encode request

- A binding that holds its workers to labels (`match.labels`): built for a binding of every plan, in a host that decides through the engine over worker lists and whose catalog says so (`StageRegistry::holding_labels`): the stock controller says it;
  the labels choose no request, a worker carries every one, and a request none of whose workers does is shed with no endpoint under `binding-labels`;
  under `pd-pair` and `epd` each list of the request is held on its own, and the shed names the side of the first list the labels leave nobody;
  an SMG gateway says it too, and its own engine holds a request it decides as its controller holds one it is asked for;
  a request that names its worker by a number counts the workers the labels leave out

- A session id issued by the engine (`issue_session_id`): a host that links the library says that it issues ids (`StageRegistry::issuing_session_ids`), lends each request an `engine::IssuedSession` and hands the id on;
  an SMG gateway does so over its own id of the request, in its own process and where it asks its controller, and writes the id on its response under the binding's header;
  the stock controller says the word by its clients' word, issues none itself, and pins the id a frame states as its request's key

- `canary`: built: a share (`percent`) of the requests of a binding of one profile, decided by the canary's profile in a host's own process or through a served controller, and drawn by the session key, or by the seed of a request that carries none (decision 7);
  also the requests of the tenants listed (`tenants`) under a catalog that says its host states each request's tenant, and the requests that carry a header (`header`), with no draw;
  a binding may name a shadow too, asked beside the requests the canary does not decide;
  a request that names another profile (`override: allowed`) is not drawn;
  in a document that matches by a fact of the request a canary decides for its own binding, asked where the decision finds the request's binding, and a share is drawn by the key of a request a routing key or a sessions rule keys there, or by the seed of a request that carries none;
  under `pd-pair` and `epd`, in the process of a host whose catalog says that a later decode is handed its pair's first decision (`StageRegistry::following_first_decisions`, which an SMG gateway says in the sum of its placing calls) or through a served controller, which says the word of itself, the canary names its profiles by side of the pair (`canary.profiles`) and takes a pair whole, an encode request's pair among them: it is asked at the pair's first decision, and a decode decided again follows what its pair says, whatever the later call states, on every road that holds the pair (a placement's later decode, `PairLists::decide` with the pair's first target, a served controller's decode call by the word its file of leases keeps), a `pd-pair` binding's also in a document that matches by a fact of the request, in such a host's process and through a served controller;
  under `epd` the canary may name a profile for the encode side too (`canary.profiles.encode`), which decides each item's encoder of a request the canary takes: the encode pass asks the canary ahead of the pair's first decision, by the same facts, and the profile is held to the binding's own encode profile as a side's is to its side's;
  where the canary names none, each item's encoder runs the binding's own encode profile, whichever profile decides the pair;
  such a pair's decode byte says that the canary decided it (`DecodePlacing::under_canary`), and its placement labels each side by the profile that ran it;
  a side's canary profile may hold a plugin stage, asked for the pairs the canary takes, over that side's workers;
  refused by the field's own path: `tenants` over a catalog that does not say so, one `profile` under a pair's plan, an `epd` binding's canary in a document that matches by a fact of the request, a pair's canary over a catalog that does not say the word of a later decode, as the stock table is, and a canary profile that would be named affinity rows of its own;
  the canary profile of a binding of one profile may read a hash ring by a place of its own, where no ring is lent and in a host that asks by the placing calls (`StageRegistry::asking_by_placing_calls`): a request the canary takes is stated that profile's places on the lent ring, in the place of the binding's own;
  such a ring place stays refused by the canary's path on a pair's side, in a document that matches by a fact of the request, under a lender whose requests a maker of its own makes, and under a controller

- An `admission` switched on: `mode: count-only` runs in an SMG gateway, in the standalone service and in a host that links the library: the engine judges and counts, and holds nothing ([the admission step](admission.md));
  the gateway's metrics page and the service's show the counts;
  `enforce` runs in a host that says it holds requests: a host that links the library, and an SMG gateway whose priority scheduler is off, under a controller or under none, whose routes keep a held request until its turn;
  a gateway beside its priority scheduler refuses `enforce` at its `mode`;
  the standalone service says that it holds requests, for the gateways that say they do: an ask that says so takes a ticket there, and any other ask is shed where it would be held;
  on an `epd` binding the service holds an encode request so too: a frame with an item takes a ticket

- A request that names its profile (`override: allowed`): built under every plan, in a document that matches on a fact of the request too, on a binding of either pair plan there, beside a pair's canary too, for a host that links the library: it says that it hands names (`StageRegistry::naming_profiles`) and hands the engine one (`InProcess::place_overriding`);
  one name decides both sides of a pair, the encode side of `epd` stays the binding's, and a decode decided again goes by the name its placement kept;
  an SMG gateway hands the name its client states in the header `x-smg-policy-profile`, in its own process and where it asks its controller (`InProcess::place_asked_overriding`), and the stock controller decides a frame by the name it states (`DecideRequest.named_profile`, protocol 3)

- `shadow`, `explain.sample`: the engine runs a single request's shadow, but not one that reads affinity rows of its own;
  it runs a pair's shadows by side at the pair's first decision and at an encode request's, and the decode side's at a decode decided again, in a host's own process and through a served controller;
  a gateway takes a document that names them, and `explain.sample` is kept by the served controller and, for a single request and a pair's first decision, by the engine in a gateway's process, where the gateway answers a record at `GET /policy/explain/{request_id}` (decision 7)

- A worker's `policy` label names its model's policy: section 3.3: built: the builder of the settings' document takes a label and binds its model, the gateway hands it its labels and the engine's table of the labels puts the document in force, a document put in force keeps the stages of a profile that did not change, the trees the engine is lent are made where a label's document first reads sent prefixes, and each labelled model runs a profile of its own;
  open: the differences from classic that section 3.3 names

- The engine over worker lists (`InProcess`): refuses a subset hint, and a request that states protocols where a worker of its list is dialed over one it does not state;
  of the recorded lines only the three hard-demand sheets, `sticky_rank`, `encode_pair`, `pair_named`, `pair_sticky`, `sticky_families`, `ruled_turns` and `ruled_pair_turns` (196), and 31 lines of `prefix_hash`, replay through it

- `round_robin`, `random`, `passthrough`, `least_load`, `power_of_two` on that engine: no sheet over a healthy pool for three of them: `round_robin`'s turns, of single requests with a route's rule and with none, replay as recorded (`ruled_turns`, 8 lines), and so do a pair's and an encode request's (`ruled_pair_turns`, 15 lines).
  A pair or an encode request whose rule takes no worker of a list, or whose prefills pair with no decode, takes no turn of a list.
  Classic asks no policy for such a request.
  Cases of the crate hold that, and no sheet's line.
  Four corners stay under `round-robin`.
  A ruled pair that names its worker by number is held to no rule's workers where that number is not read.
  Where its rule alone left nobody to count, its first decision takes no turn of a list, and a decision behind it that places the pair takes one, as classic does.
  Where the fleet's state did, its first decision is made over the lists whole: a pair that names its decode where no decode can be sent to takes its prefill by the list's turn, whatever its rule takes.
  A side that its binding's sessions rule or its picker's assignment places reads no word of the first decision: a keyed pair nobody can take, whose key the rule leaves to the rotation, takes that list's turn.
  A side that its binding's canary picks by another picker reads no word of the first decision either, nor does one that another pair binding of its model picks by another picker.
  A pair nobody can take takes that list's turn there, whichever profile decides it.
  A ruled single request of a model whose first binding states a fact of the request (section 3.1) is not held to its rule's workers ahead of its decision either: 600 such requests go 0, 400 and 200 over three workers with the first refused

- `cache_aware` on that engine: a single request whose maker names its entry by token ids (`RequestMaker::token_key`) can be decided in the host's token tree, where the host lends it, the model has no index of cache events and the profile reads sent prefixes and names the holders' rows, as the preset does: the record's first two faults do not reach it.
  A single request of token ids under a model whose index of cache events holds a block reads the index alone, where the table its decision takes read the index as holding one and a prefix stage of its profile reads cache events.
  Under a profile that reads sent prefixes, and no stage of which reads the index's holders, it can be decided in a lent token tree beside that index.
  Under a tree index the engine's own record is read by no single request that is named its rows.
  Such a request, where no tree decides it and the index does not name it, is named no holder.
  A pair's side reads that record, with its three faults, where its host lends it no token tree, and for a request given as text: a side that is lent a token tree is decided inside it for a request of token ids.
  The gateway lends each side of a pair a token tree of its own.
  A single decision that is handed its column whole can still read that record too.
  A request its host holds as text can be decided the same way in a lent string tree (`RequestMaker::text_key`), with or without an index of cache events.
  The gateway lends its string trees, and names the entry by classic's own key.
  The crate's controller lends a token tree of its own, keyed by block hashes (section 4.5).
  This row describes an index of the kind `tree`;
  section 4.5 speaks of the kind `hash`, under which a single request of token ids can be decided inside a placement map its host lends

- `consistent_hashing`, `prefix_hash` on that engine: placed on the ring the host lends (decision 3): through `place` the plain ring at the place the engine reads with the request's keys, and `prefix_hash` at the places the host's ring answers for the request's heads, where it answers for a head;
  that both are classic's is proven at stage 3;
  a host that lends none is placed on the crate's ring, which may be another worker than classic's

- `manual` and sticky sessions on that engine: the sheets of `manual` and of the sticky override's single requests (`sticky_override`) replay through the decision function, not through the engine;
  the override's sheet of pairs (`pair_sticky`) replays through the engine's one call for a host in process, under the document the routing settings give for each line: all 25 lines as recorded, the 2 of a pair with one side under `consistent_hashing` on a ring the replay lends from the line's own answers;
  the override's sheet of one key's single request, token count and pair in a gateway of many routers (`sticky_families`) replays through the same call, under the document the settings give such a gateway: all 14 of its lines as recorded;
  the three lines of a request with items under the override (`encode_pair`) replay through that call too, under the document the settings give for the line's three policies: each pair as recorded, a kept pair past the loads that would move it

- `bucket` on that engine: the same

- Prefill-decode pairs on that engine: the sheet of classic's pair choice (`pair_select`) replays through the pair's decision function, not through the engine;
  all 40 of its lines replay as recorded;
  the 8 lines behind the prefill admission's bound (`pair_bound`) and the 10 lines of a pair on one known runtime (`pair_runtime`) replay through that function as recorded, the 10 also over the classes a controller's pairing rule derives;
  the 23 lines of a pair that names its worker (`pair_named`) replay through the engine's one call for a host in process

- Encode-prefill-decode on that engine: `InProcess::decide_encode_at` decides it over a host's three lists and issues the pair's lease, and `place` places it;
  the entry declines a request held to a wire that a worker of its pair's two lists is not dialed on, places its items on the encoders dialed on a wire it states, declines a request with items where the list holds encoders and none is, and declines one that states the later decode where its decode is held to the workers that take images, or where it carries items and demands vision or a way of processing its references: a decode asked again takes no items

- The host contract of section 8.2 (`place`, `Placement`): `Placement` is built, with its call for a pair's decode decided again, and `place` for a single request, for a pair and for an encode request, with the route's rule and the decision made again, three decisions a call at most, and the later decisions of a single request, of a pair and of an encode request held to the workers the route's rule takes;
  an encode request's header for a target holds its pair, but under a binding whose decode side alone reads it for a request with an item or a decode held to images (section 8.2)

- The gateway as a host: section 9, behind `--grand-central on`, which is off by default: single requests and pairs on the HTTP and gRPC routes, a realtime session's set-up, a pair's decode asked again, a host's table of stages at the start, an encode request that carries an item on the gRPC route (section 9 names its refusals);
  every classic test of the gateway with the engine on (the bar's fourth point) is not met yet

- The controller: service, election, replication, document apply and roll back: a session restores a gateway's single leases and its pairs' sides from the pages behind its hello, and the reference link lists both;
  a session restores the pins those pages list too, and the reference link lists them, for at least the 32,768 keys it sent last and 65,536 at the most;
  a controller started anew numbers its workers anew, and restores both on the workers it has registered again, by the fingerprint of the registration key a page states beside each worker's id;
  a standby serves the snapshot's worker rows, spec status and cache index summary, and refuses its leader's health, loads, sessions, leases and gateways by name, since no entry of the log carries them (section 10.1)

- The controller on the one engine and the worker crate's structures: a single request, a pair at its prefill, its decode call and an encode request that carries its items are decided by `InProcess` over the registry's lists;
  a decision reads no load report under a document that holds a stage that keeps reports, as no stock stage does (section 10.2)

- The controller finding its own workers: a found gRPC worker's channel is clear text, so the start's client identity and its private CAs reach found HTTP workers alone

- A gateway under a controller: behind `--grand-central-address` the gateway follows the controller's worker list, runs the document the controller pushes, refuses one with a shadow outside the `single` phase as its start does, and asks the controller for a single request's worker on the regular HTTP router, a realtime session's set-up among them, and on the gRPC routes, a retry and a request held to one runtime and transport among them, for a pair's two on the HTTP pair router and on the gRPC routes, and for an encode request on the gRPC encode stage unless it carries an item and names its worker, the gRPC pair and the encode request at a first attempt and at a retry, held to one runtime and transport or to none, for a pair's later decode on both pair routes, and for an encode request's later decode on the gRPC encode stage;
  an encode request with an item that names its worker, and a pair or an encode request whose held workers the controller reads by two numbers, are decided by the gateway's own engine (section 11)

- User stages in WebAssembly and over gRPC: a document names a plugin of either kind that its host loaded in code (section 12);
  no stock program takes a list of plugins

**When it is ready.**
Three tests, all of them: requests are decided over the real data (the worker crate's registry, loads and cache records, not a copy);
the speed is classic's, by count;
and it has served traffic on a cluster beside classic.

## 15. Decisions

Moved to [`design-decisions.md`](design-decisions.md#15-decisions).

## 16. The order of work

The crate first (rule 7).
Each stage ends with a test, and the next does not start before it.

| Stage | Work | Ends when |
|---|---|---|
| 0 | The earlier gateway integration is taken out. | The gateway routes by classic alone; every classic test and bench cell is as before. |
| 1 | **The policies, proven in the crate.** Each classic policy decided by `InProcess` over worker objects: its sheet replays through that engine, and its bench cell meets classic's count. | Every line of the sheets that record a decision replays through the kept engine over worker objects. The end in full follows the table. |
| 2 | **The host contract.** `place`, `Placement`, the engine's own upkeep and membership events (section 8.2). | A test host in the crate serves every plan through `place` alone. |
| 3 | **The gateway, one change** (section 9), off by default. | The four points of section 9.2's bar; under decision 3 (a), the 47 `prefix_hash` lines and the 12 ring lines of `all_vetoed` read as recorded, count for count, through the gateway's own entry with the engine on and the recorder's own workers and prompts; a cluster run beside classic. |
| 4 | **The controller on the one engine** (section 10.2); the old engine is deleted. | The controller's own tests pass on `InProcess`; the store-backed engine is gone; each line of the four host sheets (section 13.1) is answered. The end in full follows the table. |
| 5 | **A gateway under a controller** (section 11). | A cluster run: gateways under a controller beside classic, with the controller stopped and started under load. |

**Stage 1's end.**
Every line of the 20 sheets that record a decision (560 of section 13.1's 642) replays through the kept engine over worker objects.
Each difference from classic is fixed or accepted as a named difference.
Under decision 3 (a) the 16 `prefix_hash` lines that measure a key's tokens or a spread of prompts replay there with no ring lent.
Their proof for a gateway is stage 3's.

**Stage 4's end.**
The controller's own tests pass on `InProcess`, and the store-backed engine is gone.
Each of the 82 lines of the four host sheets (section 13.1) is answered by the host's code that the controller takes from the worker crate, or by a rule of the crate's with its differences named.

Differences are named so far on two of the sheets.
The `sticky_rank` lines that the crate decides apart answer by the ring and the picker, where the gateway sets no rank (section 13.1).
11 `overload` lines answer by one rule: where ranks are worker objects, a threshold that judged an engine's summed queue judges each rank's own queue, and a usage threshold each rank's own usage in place of the mean.
For example, two ranks that queue 4 requests each under a threshold of 8 are vetoed as one worker and not as two.

The 18 `minimum_tokens` lines are answered as recorded by the worker crate's load monitor's rank cache, which no code of a controller asks.
They are not answers of the engine: it serves no rank option (`refuse_unsupported` in `document/routing_settings.rs` refuses classic's at the start), and where ranks are worker objects it picks among them by its profile.

That pick was measured once, on 2026-11-23 over `55c35100d`, outside the tests.
Under a resident-work profile with a picker of two it names the recorded ranks on 5 of the 18 lines and other ranks on 13, by four rules:

- On 6 lines classic finds no rank on a worker its cache holds nothing of, and the engine places on a ready object: one that has no report (`with_no_survivor_reporting_resident_tokens_the_in_flight_count_decides`) or, where the answer states no token capacity, one it scores by its resident tokens.

- On 3 a rank that the answer omits or reports with no token capacity is no rank to classic.
  The engine scores an omitted rank from its best reporting peer (`a_worker_without_resident_tokens_scores_from_the_best_reporting_peer`) and a rank with no token capacity by its resident tokens.

- On 3 the engine reads resident tokens and draws among equal ranks, where classic reads used tokens and takes the lowest rank (`equal_resident_work_ties_and_a_token_apart_does_not`).

- On 1 classic keeps a worker's last answer and its bookings behind a failed poll, and the monitor publishes no report of that worker (`publish_polled` in the worker crate's load monitor).
  It keeps none for the engine either: the line's report states no running or waiting request (decision 12).

Three of the lines move with how the caller counts a pick in flight and with the picker, and the count stays at 5 or 6.

### Stage 1, the first changes

Each is one small change inside the crate, with its proof.
Change 2 is a series, each behind the one before.

| # | Change | Proof inside the crate |
|---|---|---|
| 0 | Two doc links that break the docs build with default features | the docs build, before and after |
| 1 | The bench of the engine over worker objects, with `passthrough` decided by one pick | the bench's cells before and after |
| 2 | `cache_aware` reads and writes the host's two trees: the host lends its token tree and hands the entry, and a tokenized request is decided inside that tree's walk; a text request; the choice between the three records; the old record leaves | crate cases that fail before; the bench's cell; classic's `cache_aware` sheet through the engine once change 3's replay over worker objects is on main |
| 3 | A pinned session is followed first, as classic does | two crate cases that fail before; the bench's cell; the 18 recorded sticky lines through the engine over worker objects, which prove the reads from the worker object |
| 4 | A request can be held to some workers of its list | its cases |
| 5 | A decode decided again keeps its first decode | a failing case at the service's entry |
| 6 | A list's records take vision and demands from the host | the context-window sheet through records made from worker objects |
| 7 | One type owns a rank's dispatches (no behaviour changes) | the crate's tests; the bench's cell equal |
| 8 | The encode facts of a host's lists, written by one function | its case |
| 9 | A pair's side wholly over its thresholds follows its binding's rule | classic's pair sheet |
| 10 | A sampling pick steps aside for a request held to some workers | its cases |
| 11 | A row the keyed decision reads by its place honours a request held to some workers | its cases |
| 12 | A sampling pick converts a list's load reports once | the bench's cell before and after |
| 13 | A request with no routing key under a sessions rule whose assignment is `random`, at a place the rule's assignment places, is decided by one pick | cases that hold the request unmade and its pick the short path's, failing before; the bench's cell; a keyed request's pick and the sticky lines unmoved |
| 14 | A pair is decided with the host's load reports, as a single request is | a case that fails before; the bench's pair cell |
| 15 | A request with no routing key and no client's value, at a place whose one scorer is the hash ring keyed by a key's own text, is decided by one pick | cases that hold the request unmade and its pick the short path's, failing before; the bench's cell; a keyed request's pick unmoved |
| 16 | A plain single request at a place whose stages read of a request its seed and the decision's instant alone is decided with no request built | cases that hold each built-in stage that says so to its word, and the decision with its lease to the built request's at one seed; the bench's cell |
| 17 | A plain single request under round robin, `random` or `passthrough`, at a place whose scorers are `least-cost` with no send term and no signal term, is decided by one pick | cases that hold each picker and the scorer to the word that lists it, and the build's answer, failing before; the bench's cell; a host's own scorer unmoved |

One more change ran beside them: the types both engines share moved out of the old engine's file and the store's lease file into the kept engine's modules, with no behaviour change (section 5.7).

Behind them, in the crate: `random` and `round_robin` details of the short path; pairs and encode requests over worker lists; the hash ring a host lends (decision 3).
Waiting for a decision: new recorders (2), the controller's parts (10), shadow and explain on the kept engine (7).
