# Grand Central

Grand Central chooses which workers serve a request.
One versioned YAML or JSON document composes health and capacity filters, weighted scores for load or cache locality, and a picker with alternates.
Bind profiles by model and plan, keep related requests on a worker, or choose compatible workers for split requests.
The same Rust library runs in a host process and behind the standalone gRPC service.
The service validates a new document before it replaces the running one and can explain sampled picks and sheds.

## First decision

From a checkout, run the small in-process example with three ready workers.
It checks that the worker with one request in flight comes first, followed by the workers with three and five.
It needs no running service.

```sh
cargo test -p smg-grand-central --locked --lib the_pick_orders_targets_best_first_and_names_the_survivors
```

This document describes that profile.
With one profile, an omitted or empty `bindings` list uses it for every model and phase under the `single` plan.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-tried]
    score: [least-requests]
    pick: best
```

1. **Filter.**
   Start with the model's pool for the requested role.
   Hard filters run first, in their written order.
   An empty hard pass usually sheds.
   A soft filter that would empty the pool leaves it as it was before that filter.
   Overload and liveness have [fallback rules](docs/guarantees.md#decisions-and-refusals).

2. **Score.**
   Each scorer rates the rows it is asked to compare from 0 to 1, higher first.
   The combined score is a weighted average.
   A bare name has weight 1.
   A mapping puts the weight beside that scorer's other parameters.
   In the next document the weights give `least-load` three quarters of the combined score.

3. **Pick.**
   Every profile has one picker.
   A pick carries up to four ordered targets.
   A shed gives a reason and a stage or constraint: the one that stopped the decision, but for two sheds of a pair.
   The picker can narrow the comparison before scoring.

```yaml
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - least-load: { weight: 3 }
      - least-requests
    pick: best
```

## Built-in stages

The stock filters, scorers and pickers stand on [a page of their own](docs/stages.md), each with its rules, its parameters and their defaults.

## Signals a decision can read

What feeds each signal, and the views a host supplies, stand on [the embedding page](docs/embedding.md#signals-a-decision-can-read).

## Run it

The standalone service stands on [a page of its own](docs/service.md): its flags, its worker discovery, the calls it serves and the client a host calls it with.
A host that decides in its own process reads [Embed the engine](docs/embedding.md).

An SMG gateway that asks the service runs in *remote mode*.
Remote mode is a preview in this release.
It works as these pages say, within the limits they list, and its behaviour and its wire may still change in a later release.
[What remote mode cannot do yet](docs/run-as-a-service.md#what-remote-mode-cannot-do-yet) and [What works where](docs/what-works-where.md) list the limits.

An SMG gateway under the service places its pair router's token count itself.
[A gateway that calls the service](docs/service.md#a-gateway-that-calls-the-service) says why.

The stock controller reads a worker's circuit-breaker bit from two places.
They are the worker's own object, and a veto of the asking gateway that holds, as its breaker's open window does.
Such a veto takes the worker out of that gateway's decisions, and no rule lifts it.
It ends by its length, or by a lift of the gateway that said it.
Its row reads as stalled too, as under every veto of that gateway, so a filter that reads the stalled bit refuses it.
The object's breaker hears a request's end from a gateway's `Completed` frame, for a lease on file and for a request the gateway decided itself: the service page has [the rule](docs/service.md#what-each-call-does).
The SMG gateway sends such a completion for each request it asks its controller for.

## Extend it

A Rust stage, a WebAssembly component and a gRPC plugin stand on [a page of their own](docs/extending.md).

### Register a Rust stage

[Register a Rust stage](docs/extending.md#register-a-rust-stage) on that page shows how a host registers one.
[A stage with parameters](docs/extending.md#a-stage-with-parameters) shows a scorer with typed parameters.

## Policy document reference

The document's fields, its bindings and its plans stand on a page of their own: [The policy spec](docs/policy-spec.md).

## Guarantees and limits

What a decision books, what the service refuses and how a spec is updated stand on [a page of their own](docs/guarantees.md).

## Explain and metrics

Sampled decisions, the service's series, the plugins' stats and the gateway's routing metrics stand on [a page of their own](docs/metrics.md).

## Presets

Each preset's spec, and the presets a host builds in code, stand on [a page of their own](docs/presets.md).

## Cost and regression gates

The benchmarks, the gates and how a gate judges stand on [a page of their own](docs/benchmarks.md).

## A worker's row

A worker's row, its bounds and the door that writes it stand on [a page of their own](docs/worker-rows.md).
So do the reads of a host that keeps worker objects, and the worker jobs of a host with a local store.

## Admissions

A document lists its admissions under `admissions`, and a binding names one: `admission: NAME`.
An admission states load limits, rate limits or both.
An SMG gateway, the standalone service and a host that links the library run one that is on.

Under `mode: count-only` the engine judges and counts, and holds no request.
Under `count-only` at the whole `share` a judged request books no part of a load limit ahead of its send.
At a `share` under 1, and under `auto` in a host that states its count of hosts, a request that passes keeps its part booked until its send.
The standalone service judges at the whole `share`, whatever the spec states.

Under `enforce` the engine holds a request, where the host says it holds requests.
An SMG gateway says so where its priority scheduler is off: its routes keep a held request, with no byte sent, until its turn.
Beside its priority scheduler it refuses `enforce` by the mode's path, at its start and in a pushed spec.
Under a controller its route asks the controller again with the ticket, at the turn the controller tells.
With no answer in time a gateway places no request of a band that its own spec holds, and the request gets the gateway's own ticket.
A request that has a ticket keeps it: the ticket keeps an ask that is still out, and the gateway asks again where none is.
An ask that cannot leave, now or later, ends its ticket: the gateway gives it up, and its own engine decides.
When a session stands, the gateway asks once for each ticket it holds.
A new leader files an older leader's tickets by band, then by number, ahead of its own.

The standalone service says that it holds requests too, for the gateways that say they do.
An ask that says its host holds requests takes a ticket there, and any other ask is shed where it would be held.
The service holds an encode request of an `epd` binding so too.

Every host runs each rate limit of an admission that is on, once for each request at its first decision.
Each tenant has its own budget.
Requests that state no tenant share one budget of the limit's own amounts.
If any limit has no room, the request is refused and spends nothing in any limit.
It takes no ticket or worker.
The gateway answers HTTP 429 under `policy_rate_limit_exceeded` and names the amount that had no room.
Where a retry can help, `Retry-After` gives the wait in seconds.

The standalone service charges a request at the ask it decides, by the size the ask states of the request's body.
It counts each tenant's whole budget across all its gateways and reads no `share`.
A gateway under it still counts what it decides alone, by its `share`.

`tokens_per_minute` charges the whole stated prompt at the decision.
A good end settles that charge with the reported prompt and answer counts.
The standalone service settles them for each request that it decides, at the end that the request's gateway reports of its lease.
A pair's is its decode's end, and so is an `epd` request's.

A document lists an admission's limits under `rate_limits`, and each is checked for its shape.
Each limit states at least one amount of its own.

| Field | What it holds | Default |
|---|---|---|
| `requests_per_minute` | Requests a minute, from 1 to 4294967295. | No budget |
| `tokens_per_minute` | Tokens of every kind together a minute, from 1 to 4294967295. | No budget |
| `output_tokens_per_minute` | Answer tokens a minute, from 1 to 4294967295. A good end charges the reported answer tokens. | No budget of its own |
| `burst_s` | The seconds of each rate that its bucket holds, from 1 to 60. | `60` |
| `tenants` | Amounts for named tenants, by listed tenant id. Each entry takes one or more of the three amounts above, with the same bounds. | Empty |

An amount the entry leaves out is the limit's.
Every tenant uses the limit's `burst_s` and the admission's `share`.
A host that states no tenant runs a limit without tenant entries and counts every request under the shared budget.

- In a limit or a tenant entry, the reader reports “unknown field” for `by`, `mode`, `uncached_tokens_per_minute` or `cached_tokens_per_minute`.
- At a limit or tenant entry with no amount, the refusal asks for “one amount at least: `requests_per_minute`, `tokens_per_minute` or `output_tokens_per_minute`”.
- At an amount of zero, it asks for “a whole number from 1 to 4294967295”.
- An unlisted id or `*` is refused at `admissions.NAME.rate_limits[N].tenants`.
  The refusal asks for “the id of a tenant that the document's `tenants` lists, and not `*`”.

| Series | What it counts |
|---|---|
| `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}` | The results `passed`, `refused` and `past-bound`. Only `refused` has an `amount` label (`requests`, `tokens` or `output_tokens`). |
| `smg_policy_admission_rate_limit_counters{admission,rate_limit}` | The number of tenant counters held, up to 65,536. The shared budget takes no place in this gauge. |
| `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}` | Answer tokens reported at good ends, under the `kind` `output`. One row if the limit or any tenant entry sets an output budget. |

A new tenant past the table's bound passes this limit uncounted (`past-bound`).
The limit logs this once per document.

A limit keeps its counters and counts across an applied document by its admission's name and place in the list.
The new amounts apply at once.
A list position with no earlier limit or an admission with a new name starts with full budgets.
When the limit gains its first output budget or loses its last, each tenant keeps what it spent of requests and tokens.
A new output budget starts full.
The limit's rows start from zero there, as a new limit's do, and a scrape reads that as a counter reset.

A binding names an entry of `admissions` or leaves `admission` out.
The policy spec has [the section's fields](docs/policy-spec.md#admissions).
[The admission step](docs/admission.md) and [the rate limit](docs/rate-limit.md) are the designs.

## What is not built yet

Each item opens with what is not built.
The rows under it say what the build does instead, and often what runs beside it.
An item that is not planned says so in its first row.
Each refusal that prints "is not in this build" has an item here.

- A media demand for one side of a pair.
  A request's image demand holds both sides: a host cannot state it for the prefill alone.
  No stage reads a demand: the engine keeps only the workers that meet it, before any stage runs.
  The service page has [the rule](docs/service.md#holding-a-decision).

- A worker's number counted only among workers that carry all of the binding's `labels`.
  The engine takes the field under every plan, from a host whose stage catalog says that it holds labels: `StageRegistry::holding_labels`.
  The stock controller and the SMG gateway say so.
  Today a request that names its worker by a number counts the workers that the labels leave out too, and a number that reaches one of them is shed.
  An empty list sets nothing.

- A binding's labels at an SMG gateway's draw of a router family, in two cases.
  A router family is one router of the gateway and its pools of workers.
  A gateway of several routers draws one family for each request, weighted by the sizes of each family's pools.
  The cases are a request that names no model, and a model whose first binding asks a fact of the request.
  The draw is handed the model alone.
  It counts no labelled worker there.
  The families keep their pools' sizes, for such a model those that a binding of it places.
  The drawn family holds the request to its own labelled workers, or sheds it.

- A binding's labels on two kinds of call at an SMG gateway, which read no binding by design.
  They are a provider's request, and a call that the gateway sends to every worker or to the first healthy one.
  Where the gateway serves more than one model, its regular HTTP router states a request that names none under the wildcard `unknown`: a labelled binding that names a model does not take it.

- A match by a request's estimated uncached tokens (`match.uncached_tokens`) under a host that states no estimate, on a `pd-pair` or an `epd` binding under the standalone service, and beside the things below.
  The engine's placing calls take the estimate, so a host that asks by them takes the field on a binding of any plan: `StageRegistry::asking_by_placing_calls`.
  The standalone service takes the field on a `single` binding alone: no frame carries an estimate, so the service takes one where it decides the frame, by its own index of cache events.
  It refuses the field on a `pd-pair` and on an `epd` binding: no frame of theirs is estimated.
  Every other host refuses the field.
  In a host's own process the field stands beside `override: allowed`: a request that names its profile is estimated once, where the binding that takes it is looked up.
  The standalone service refuses `override: allowed` on a binding that matches by the estimate, and on a later binding that can take the same request.
  It refuses two such bindings that name two keys, or whose profiles read a hash ring by two rules or one alone: a frame's key and its ring places are read where no estimate is taken.
  It refuses a key or a hash ring's reading on such a binding that states `max`, unless a later binding takes every request.
  Where a frame is made no estimate is taken: a prompt longer than `max` finds no binding there, so its frame states neither a key nor a ring's place.
  A gateway that decides a request itself, with no answer of the service in time, estimates it by its own index: that index hears no worker of the service's list, so the request counts whole.
  A frame's blocks are of the size its gateway cut them at: cut at another size than the workers', none matches the service's index, and the request counts whole.
  A frame that names its worker is matched by its whole prompt in the standalone service, and so is a frame over no list.
  A pair's estimate reads its prefill list alone, and so does an encode request's, with an item and with none.
  A pair's decode that is decided after its prefill takes no estimate: it is decided by the number of the pair's first call.
  The field stands beside an admission that holds requests: a ticket keeps the depth its request's estimate read, and the call at the ticket's turn matches by it.
  The estimate reads the model's index of cache events alone.
  It reads no record of sent prefixes and no tree a host lends, and under a lent placement map it reads the whole prompt.
  The policy spec's page has [the field](docs/policy-spec.md#the-estimated-uncached-tokens).

- A binding that matches on a fact of the request, beside a shadow whose profile reads who holds a prompt and beside the things below.
  The fields are `match.prompt_tokens`, `match.uncached_tokens`, `match.tenant`, `match.priority` and `match.header`.
  A document that states one is refused where a binding of it states a shadow whose profile reads who holds a prompt.
  A target source in a routing key is taken where the key is.
  It stays refused in a document a binding of which matches by `match.uncached_tokens`, under a host that states the estimate for that binding's plan.
  Such a document's profiles that read a hash ring (`consistent-hash`) may read it by two rules for one model's requests: a prompt's heads at two depths, or its heads beside the routing key.
  That holds under a host whose requests state the places of the profile that decides them: one that lends no ring, and one that asks by the placing calls (`StageRegistry::asking_by_placing_calls`), as an SMG gateway does.
  Each request is then stated the places of its own binding's profile, and a profile a request names is stated its own.
  A shadow of another rule than its binding's own profile is lent no ring: its stage places by a ring of its own.
  The standalone service takes two such bindings too: a frame's one list of places is the deciding profile's, at the gateway that makes the frame and at the service.
  The deciding profile is the request's own binding's, or the one the request names.
  The service reads the places a frame states by that profile's word: the routing key's own place, or the places of the prompt's heads.
  One binding differs: where its own profile places a routing key by its own text, a named request's frame states that key's place alone.
  Under a host that lends its ring and makes its own requests, a second one of another rule for one model's requests is refused at its own path, the later name.
  A host whose own maker states a request's places by the model's answer (`Engine::states_key_place`, `Engine::states_head_places`) says that it lends its ring (`StageRegistry::lending_rings`).
  One that does not say the word has its requests of a second rule decided by the first rule's places.
  The two sides of one `pd-pair` or `epd` binding read the ring by one rule in any host, and a canary's profile by its binding's rule: one request has one list of places.
  A host whose requests state the deciding profile's places refuses the later side of another rule at its own path (`bindings[N].profile.SIDE`), in words that name the binding's plan.
  The sides are read in their names' order, `decode`, `encode`, `prefill`, so a pair's later side is its `prefill`.
  A second one that no binding names and no request can name is refused at its own path too, whatever its rule.
  A `pd-pair` or an `epd` binding that names no canary may name such a profile on a side.
  Such a document holds one profile that reads who holds a prompt (`prefix-affinity`, `warmup-slice`) for a model's requests, or several that read the same rows.
  A second one that reads rows of its own is taken by a host that asks by the placing calls (`StageRegistry::asking_by_placing_calls`), an SMG gateway among them: that host keeps a table of holders for each.
  The standalone service refuses it at the later of the two bindings.
  Each refusal names the path of what stands beside the field.

- Two session keys for the bindings one request can be taken by, under a host that reads a key's sources by the model: not planned.
  `AppliedSpec::key_sources_of` serves such a document, and no host of this repository reads a key's sources by the model.
  The document matches on a fact of the request, and two such bindings name rules of different headers, or one alone names a rule that issues an id (`issue_session_id`), or one of them names none.
  The engine takes that from a host whose stage catalog says it keys a request by the request's own binding: `StageRegistry::keying_by_binding`.
  Over any other catalog the validator holds such bindings to one key.
  It refuses two that name two keys by the later binding's path (`bindings[N].sessions`), and names the earlier binding.
  `AppliedSpec::key_sources_for` then answers that one key by the model.
  An SMG gateway's stage catalog says so through `StageRegistry::asking_by_placing_calls`, which says each thing that the placing calls keep by themselves.
  The stock controller says it by its clients' word: a decision takes the key a client's frame states, and the controller derives none.
  So a client owes one thing: the key it states is read by the sources of the binding that takes the request.
  `InProcess::place_asked` keeps that.
  A client that reads the sources by the model states the key a model's bindings name alike.
  Where they name two keys it states none for a model whose first binding matches on such a fact.
  The controller pins no request of that model, and says no word of it.
  A host that links the library and asks the engine by the placing calls alone makes the same call.
  One whose own maker asks `AppliedSpec::key_sources_of` calls `StageRegistry::keying_by_binding` itself.

- A routing key in a document that matches on a fact of the request, under a host that reads a key's sources by the model.
  The engine takes the key, on a binding of any plan, from a host whose stage catalog says it keys a request by the request's own binding: `StageRegistry::keying_by_binding`.
  Each of a pair's two decisions reads the key off the binding that takes its own request, and so does an encode request's pair.
  The key places the pair's sides alone: each item's encoder is picked by the item's own key.
  Over any other catalog the validator refuses it by its path (`bindings[N].routing_key`).

- A `pd-pair` or `epd` side's shadow that reads who holds a prompt or a hash ring, beside a match on a fact of the request.
  No host takes such a shadow, wherever in the document the match stands.
  The validator refuses each at the side's own path, `bindings[N].shadow.prefill` or `bindings[N].shadow.decode`, in words that name the binding's plan, the side's shadow and what it reads.
  A single's shadow that reads who holds a prompt is refused beside such a match too.
  A side's own profile may read the ring there on a binding that names no canary: what answers for a model's place on a lent ring names no side's shadow.
  Any other shadow of a side stands there: each of a pair's decisions, an encode request's too, asks the shadows of its request's own binding.

- A target source in a document that matches on a fact of the request, under a host that reads a key's sources by the model.
  The engine takes the source where it takes the key: from a host whose stage catalog says `StageRegistry::keying_by_binding`.
  A request's number is then read off the key of the binding that takes the request, and off no other binding's.
  A request whose own binding names no target source is placed as one that names no worker, also where another binding of its model names one.
  Over any other catalog the validator refuses the key by its path (`bindings[N].routing_key`), and the target source goes with it.
  No refusal names the source's own path there.

- A target source that a request's estimate could choose where its whole prompt would not find it, in a document a binding of which matches by `match.uncached_tokens`.
  The engine takes a target source in such a document: the number is read off the key of the binding that the request's whole prompt finds.
  A request that carries the number takes no estimate, and one that carries none is decided by its one estimate.
  The validator refuses a source on a binding that the estimate can give a request whose whole prompt finds a binding that does not name the same one, or no binding.
  It names the source's path, in words that name the estimate.

- A side of a `pd-pair` or an `epd` binding whose profile reads who holds a prompt, beside a match on a fact of the request.
  The encode side is among them, and the match may stand on any binding of the document.
  A side whose profile reads a hash ring is refused there too where its binding names a canary, the canary's sides among them.
  Each refusal names its path.

- A plan chosen by a fact of the request.
  The bindings that can take one model's requests state one plan.
  Under `pd-pair` or `epd` they state one `overload` block.
  One that differs is refused by that field's path, with the binding it differs from.
  A `single` binding behind a `pd-pair` or `epd` binding that asks a fact is refused so, since it matches a pair's request too.
  Its cure is a binding of that plan and those models that asks none, written between the two.
  The canaries of such bindings may name a decode profile each: a later decode of a canary's pair runs the canary's of the binding its own call's request finds.
  Where that binding names no canary, the pair runs the binding's own decode profile.
  Such bindings can differ in the rest of `match`, in the prefill profile, in the encode profile and in `sessions`.
  Two bindings of either plan may name a decode profile each, beside a canary too: each of a pair's decisions runs the decode profile of its request's own binding.

- An `overload` block chosen by a fact of the request: not planned.
  A host builds its workers with one default set of thresholds, so a document's bindings say the block's switch once.
  An SMG gateway's routes read one shed word for the process, and its start refuses a document whose bindings differ on either word.

- A binding that matches on a tenant or a priority band (`match.tenant`, `match.priority`) under a host that states no such fact.
  The engine takes each field from a host whose stage catalog says it states that fact: `StageRegistry::stating_tenants` and `StageRegistry::stating_priorities`.
  The stock controller says both: its clients' frames state the two facts.
  An SMG gateway says both, with its priority scheduler on or off.

- A `sent.` term on a load limit of the encoders' pool.
  Every build refuses a load limit of the encoders' pool that names a `sent.` term.
  A load limit of the `single` side reads `sent.uncached_tokens`, in a host's own process and in the standalone service.
  The standalone service takes a request's size there from its own index of cache events: the prompt's tokens less what the deepest holder holds.
  A load limit of the `prefill` or `decode` side reads it in a host's own process alone, where `pd-pair` and `epd` bindings alone name its admission.
  Every other load limit refuses the name.
  What an admission runs stands under [Admissions](#admissions).

- A placed request put out before its first data frame, for the kinds of request that an SMG gateway never puts out: a queue's `can_preempt`.
  The gateway takes the word, and puts no such request out: the hold's guide lists [the kinds](docs/hold-low-priority-requests.md#which-requests-it-holds).
  It runs the word for every other request, alone and under a controller, ahead of an answer's first data frame.
  Under a controller the standalone service names the lease of a request that an arrival may put out to the gateway that holds it.
  A Rust program that links the crate runs it, through `InProcess::preemptible`: in its own process, and under a controller for a request that the controller's answer placed.
  The policy spec has [the word](docs/policy-spec.md#admissions).

- A picker that places by the `sessions` rule on the encode side of an `epd` canary (`canary.profile.encode`): the validator refuses it by its path.
  It refuses such a picker in the binding's own encode profile too, by its path (`profile.encode`).

- A `canary` by `tenants` under a host that states no request's tenant.
  An SMG gateway states it.

- A canary that gives one name under `pd-pair` or `epd`.
  The plan requires a map by side at `canary.profile`.

- A `canary` under `pd-pair` or `epd` in a host whose stage catalog does not say that a later decode is handed its pair's first decision.
  A catalog says so by `StageRegistry::following_first_decisions`.
  An SMG gateway's stage catalog says so through `StageRegistry::asking_by_placing_calls`, which says each thing that the placing calls keep by themselves.
  The stock controller takes such a canary over any catalog: its file of leases keeps whether the canary took a pair.
  The pair's decode call follows that record.
  A `canary` on a `single` binding is decided in a host's own process and through the stock controller, by `percent`, by `tenants` or by `header`.
  A `canary` on a `pd-pair` or an `epd` binding is decided in the process of a host whose catalog says so, by the same three.
  It is decided through the stock controller too.
  It names its profiles by side of the pair (`canary.profile`), and a pair falls on one side at its first decision and at its decode decided again.
  Under `epd` that pair is an encode request's.
  The canary may name a profile for the encode side too (`canary.profile.encode`): it places each item of a request the canary takes, and the binding's own encode profile places every other request's items.
  A canary stands beside a `shadow` on its binding.
  A canary stands in a document that matches on a fact of the request, on a binding of each plan: a request is asked the canary of the binding it takes.
  A `single` binding's canary takes a profile that reads cached blocks behind a profile that reads none, as `cache_aware` behind `least_load`.
  A request the canary takes is then named the workers that hold its prompt, and every other request is named none.

- A canary profile that reads cached-block rows another way than its binding's profile.
  A copy of `cache_aware`'s stages with one plugin stage is such a profile behind `cache_aware`.

- A canary profile with cached-block rows of its own, on a side of a `pd-pair` or an `epd` binding.
  So is one in a document that matches on a fact of the request, and one beside a `shadow`.
  The validator refuses each by the canary's path.

- A canary profile with a hash ring place of its own, on a side of a `pd-pair` or an `epd` binding or in a document that matches on a fact of the request.
  So is one under a host that lends its ring and makes its own requests: such a host states a request one list of places, by the word of its binding's own profile.
  So is one under the standalone service: a frame states one list of places too, until a frame can state the canary profile's.
  The validator refuses each by the canary's path.
  A `single` binding's canary takes such a profile under a host that lends no ring, and under one that asks by the placing calls (`StageRegistry::asking_by_placing_calls`), as an SMG gateway does.
  A request the canary takes then stands on the lent ring by the canary profile's place, and every other request by the binding's own.

- The record of sent prefixes on a standby.
  A standby starts with an empty record.

- The wire's `prompt_text`.
  A controller does not hash a foreign host's text yet.
  It answers such a request `Busy`, as before.

- Cache events from an engine that asks for a key.
  A worker object's engine connection carries no key, so an engine that asks for a key gives the stock controller no stream.
  Every replica of the stock controller opens a cache-event stream to each gRPC worker whose row asks for events and names a model.
  A row that a `RegisterWorker` call registered keeps its stream while the active document reads no index.
  A row the controller's discovery made states its word again behind each document applied later, and once more one check interval behind that.
  A host built with the `worker-host` feature has the feed's two parts: `worker_host::KvAdapter` writes a worker's cache events to the index, and `worker_host::KvHost` gives each event subscription its row.
  A host that opens a row's feed without the row's cache group state clears the row's blocks and cursor first, so the subscription starts at the head of the stream.
  Where the row's earlier stream is still being removed from it, the opening waits for that removal's end: the new subscription then reads no cursor the removal takes away, and the removal passes over none of its batches.

- An engine connection over the host-local ZMQ wire.
  The stock controller hands each worker object a gRPC connector alone, and an object connects to its engine at its first use.
  A worker that serves only the ZMQ wire gets no connection there, so nothing that controller reads from an engine reaches it for that worker.
  The controller sends such a worker no health probe: a row that names its one gateway is host-local, and the controller cannot dial it.
  Its row turns ready by its registration's connect signal, which a row whose policy turns probes off gets; with its probes on, nothing readies it yet.
  No field of a registration or of a worker object names a gateway yet, so the controller's doors refuse a worker of that wire.

- A probe with a key, but for an HTTP worker the controller's discovery found: its probe carries the worker key of the controller's start.
  The probe of any other worker carries no API key.
  An HTTP worker's URL userinfo goes out as Basic authentication, as the HTTP client sends it for every call.
  A gRPC worker's channel cuts the userinfo, so its probe carries no credential.

- A worker's count of failed probes kept across a change of leader.
  A new leader counts from nothing, and no word on a standby's stream carries the count yet.

- A rate limit's counts kept across a change of leader.
  A new leader does not have the old leader's counts.

- A spec store with more than one controller.
  A standby gets its documents from a file only.
  A controller's start refuses a spec store beside a lease that another replica can take, and prints "a standby follows a file's generations alone in this build".

- A leader's worker list copied by a standby under TLS.
  A standby copies it only where the controllers start without `--tls-cert`.

- A veto of the liveness kind that an SMG gateway says over its link.
  Under a controller the gateway runs no liveness sweep and polls no load, so it holds no such doubt.
  It says its circuit breaker's veto where another worker stands, and lifts it once a told status puts that breaker on trial.
  A host says either kind with `Link::veto`.

- A plugin that a stock program loads.
  The document's `plugins` block names a plugin that a host loaded in code, a WebAssembly component or a gRPC service.
  Neither the gateway nor the stock controller takes a list of plugins yet.

- A load report told to a stage that keeps reports (`Lifecycle::keeps_loads`), under a controller.
  A controller tells none yet, so a spec that holds such a stage reads no load report under it.
  No stock stage keeps reports: [What a stateful stage hears](docs/extending.md#what-a-stateful-stage-hears) has the rule.

- A plugin's state dump in the snapshot call, `GetSnapshot`.
  The plugins slice tells each plugin a controller was handed: its name, the digest of its bytes, its instances, its traps, its budget hits, its declines and whether its breaker is open.
  A row's `state` is empty: a plugin can be asked for no dump yet.
  A stock program loads no plugin, so the stock controller's slice answers empty.
  The call tells where the session keys it states are pinned, 128 keys a call at most, and never the whole session table.
  It also refuses a request for identifiers in clear.

- A dry run of an audit.
  `DRY_RUN` checks a spec as an enforce's: [An audit](docs/guarantees.md#an-audit).

- A named successor's claim on the lease past one renew period.
  A standby that reads the name steps one renew period behind it, and a candidate that reads none takes one look later.
  A named standby that is gone has no claim.
  `Leader` says who took.

- TLS on a gRPC worker's channel.
  The channel is clear text, so the client identity and the private CAs of a controller's start reach its HTTP workers alone.

- A second sessions rule named by one binding.
  A prefill-decode pair with `manual` on one side beside a side the sticky override places would need one.
  The routing settings refuse that pair, and the refusal names three ways out: `manual` on both sides, `consistent_hashing` in the manual side's place, or the override off.
  A document meets the same lack at the validator, which prints "a picker that places by the sessions rule on a side the rule's `sides` leaves out" at the path of that side's profile, the binding's own or its canary's.

- A gateway that asks a standalone controller for an encode request with an item that names its worker.
  Its regular HTTP router asks for a single request, typed or streamed through, for a multipart transcription and for a realtime session's set-up.
  Its HTTP pair router asks for a pair, and for the pair's decode again behind its prefill.
  Its gRPC routes ask for a single request's first attempt and retry.
  They ask for a pair's first attempt and its retry, and the gRPC encode stage for those of any other encode request.
  A pair or an encode request held to one runtime and transport is asked under the one number the controller reads its held workers by.
  The gateway itself decides such a request where no one number names them.
  Its gRPC pair route asks for a pair's decode again behind its prefill too, and its gRPC encode stage for an encode request's, by a call that states no hold.

- These things of a followed worker's dial, on an SMG gateway under a controller.
  The gateway presents no client certificate to a followed worker, so `--client-cert-path` and `--client-key-path` reach none.
  It gives a followed worker no key: `--api-key` is no such worker's key.
  And a followed worker that discovery did not find by an `http://` address is dialed over HTTP/1.1 on a clear-text URL, also under `--upstream-http2`: its row states no HTTP/2.
  The gateway's request timeout, the idle timeout of its pooled connections and its private CAs do reach a followed HTTP worker.

- A certificate of its own on an SMG gateway's dial of its controller.
  Under `--grand-central-ca-cert-path` the gateway dials under TLS and proves the controller's certificate by that root.
  It presents none, so the controller takes the gateway's name as told (`--identity-as-told`).

- A session id that the engine issues (`issue_session_id`), sent back under `x-request-id`, at an SMG gateway: the gateway writes its own id of each request under that header.
  The refusal prints "issuing a session id under `x-request-id`" at `sessions.<name>.issue_session_id`, and tells the way out: name another header ahead of that one.

- A field that needs an ability which the host program has not declared on its stage catalog.
  A Rust program that links the crate declares each ability by a call on its catalog, and the validator refuses a field whose call is missing, by the field's path.
  [What works where](docs/what-works-where.md) says what an SMG gateway and the standalone service take.
  Three matchers have items of their own above, and print "the tenant matcher", "the priority matcher" and "the uncached-tokens matcher".
  Every host accepts a list of tenant ids with empty entries in the document's `tenants`.
  A tenant's `max_priority` needs `StageRegistry::stating_tenants`, `StageRegistry::stating_priorities` and a build with the `in-process` Cargo feature.
  Its refusal at `tenants` prints "a tenant's highest band".
  Without `StageRegistry::holding_labels`, a binding's `labels` prints "holding a binding's workers to labels".
  A binding's `override: allowed` prints "the profile override header": it needs `StageRegistry::naming_profiles`.
  A sessions rule's `issue_session_id` prints "issuing a session id": it needs `StageRegistry::issuing_session_ids`.
  An admission with a load limit prints "an admission that a binding names, under a host that states no priority band": it needs `StageRegistry::stating_priorities`.
  That admission's `mode: enforce` prints "an admission in `enforce`, under a host that holds no request": it needs `StageRegistry::holding_requests`.
  A limit with tenant entries in an admission that is on needs `StageRegistry::stating_tenants`.
  The refusal prints "a rate limit's amounts for a tenant, under a host that states no tenant" at `admissions.NAME.rate_limits[N].tenants`.
  A queue's `order: tenant-fair` prints "an order by tenant, under a host that states no tenant": it needs `StageRegistry::stating_tenants`.

- A plugin at two places of one profile: a profile names a plugin once, as a filter, as a scorer or as its picker.
  The refusal prints "a plugin at two places of one profile" at the second place's path.

- A rate limit's amount that a `share` written as a number brings under 1, in an admission that a binding names.
  The refusal prints "a rate limit's amount that times `share` is under 1" at the amount's own path.
  The validator checks `admissions.NAME.rate_limits[N].AMOUNT` before `admissions.NAME.rate_limits[N].tenants.ID.AMOUNT` for each limit.

- A count of hosts on an SMG gateway: the gateway states none in this build.
  An admission's `share: auto`, written or left out, reads the whole there: the gateway is one host alone, and says so in one line at a document's start.

- An admission with a load limit that its bindings do not state alike.
  Among the bindings of one plan that take one model's requests, one such admission is named at the most, and its bindings there state the same `labels`.
  All bindings of one such admission keep one tally of sends on each side: the same `sent_ttl_ms` and `sent_report_delay_ms`.
  The refusal prints "a second admission among a model's bindings of one plan" or "an admission whose bindings of one model state other `labels`", or it ends "profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`", each at the later binding's `admission`.

- An admission that a binding names, in a build of the crate without its `in-process` Cargo feature: no engine there keeps a load limit or counts a rate limit.
  The refusal prints "a rate limit of an admission that a binding names" at `admissions.NAME.rate_limits`, or "an admission that a binding names" at `admissions.NAME`.
