# Glossary

This page lists the words an operator meets on Grand Central's pages, in the order an operator meets them.
Each word has its meaning in one or two sentences, with any other name the pages have for it.
The last column names other things that the pages use the same word for.
Every word here is one the crate's own pages use.

## First words

[The README](../README.md) uses these words first.

| Term | What it means | Not to be confused with |
|---|---|---|
| Grand Central | The part of the SMG gateway that chooses a worker for each request; the same library also runs as a standalone service. | |
| worker | One model server that can answer requests. | |
| policy spec | The YAML or JSON document that holds Grand Central's rules. The reference and the design call it the policy document, or the document. | |
| built-in policies | The gateway's own routing policies, which choose the workers while Grand Central is off. The design and the pages on metrics, stages and embedding call them classic. | |
| controller | The standalone service, the `smg-grand-central` program, which gateways ask for decisions over gRPC. The pages also call it the service, the stock controller or a served controller. | |
| engine | Grand Central's decision code: it takes a spec, a request and a list of workers, and answers with a decision. | A worker's engine, which is the model server itself. A runtime family, in `view.engines`, the first name of `view.runtimes`, and in the label value `engines`. |
| host | A program that embeds the engine: the SMG gateway, the standalone service, or any program that links the library. | |
| profile | One named way to choose a worker: filters, then scorers, then one picker. | |
| binding | A rule that says which requests use which profile; the first binding that matches decides. | |
| filter | A stage that removes workers that should not get the request. | |
| scorer | A stage that rates each worker that is left, from 0 to 1. | |
| picker | The one stage that chooses from the scores. | |
| shed | A decision that finds no worker: a refusal, with a reason and a name for what refused it, such as `binding`. The pages also say that a request is declined. | |

## A first run

[Try it in five minutes](try-it.md) shows these at work.

| Term | What it means | Not to be confused with |
|---|---|---|
| `--grand-central on` | The gateway flag that lets Grand Central choose the workers, in place of the built-in policies. | |
| `--policy-spec` | The gateway flag that names a policy spec file to run, in place of the spec that the routing flags, such as `--policy`, amount to. | |
| decision record | What Grand Central kept of one decision, read at `/policy/explain/{id}`. | |
| explain | Keeping a sample of picks and sheds to read later. Under `explain.sample: N`, each deciding thread keeps every Nth, so a larger N keeps fewer. Zero, the default, keeps none. | |
| routing key | A value in the request, such as a header, that keeps related requests on one worker. | |

## How a decision works

[How a decision works](how-a-decision-works.md) follows the steps, and [Route by load](route-by-load.md) has the numbers of a worker's load.

| Term | What it means | Not to be confused with |
|---|---|---|
| stage | One filter, scorer or picker. | |
| plugin | A stage that runs outside the crate's own code, as a WebAssembly component or a gRPC service; the host loads it, and a spec can name it. | |
| hard filter | A filter that may remove every worker. | |
| soft filter | A filter that is skipped when it would remove the last workers. | |
| weight | How much one scorer counts against the others in the combined score; 1 by default. | |
| pick | A decision's answer when a worker is found: the chosen worker and up to three alternates, best first. | In a profile, the field `pick`, which names the picker. |
| `best` | The picker that chooses the highest combined score; a seeded draw breaks a tie. | |
| target | One worker that a pick names, or the two workers of a pair. | A target entry: see its own row under Sessions. |
| lease | A pick's booking of its worker for the request. A completion or a release ends it; so does the service's dispatch deadline, or a repeat marked `again`. | The leader election's lease, which the leading replica of the service holds. |
| issue | The moment a decision gives out a pick; the pick's lease books its worker from then. | Issuing a session id: see `issue_session_id`. |
| dispatch | The sending of a picked request to its worker, and the gateway's report of it; a send enters the tally of sends at its dispatch. | |
| completion | The report that a request ended, with its status; it ends the request's lease. | |
| release | The report that a picked request was given up; it ends the request's lease too. | |
| draining | The state of a worker that a drain has marked as leaving: it gets no new request. A removal drains the worker, waits its drain window, then removes it. | A worker's drain rate, a number of its load report that `least-load` reads; a gateway's own drain at its shutdown. |
| KV cache | A worker's cache, kept in token blocks. The cache stages favor a worker whose cache holds a request's prefix, and each worker reports how full its cache is. | |
| overload | A worker's state once it reaches a load limit of its role, by default 8 queued requests or 0.8 KV-cache use. A standalone controller reads the registration's thresholds. | *Overloaded* under a load limit, an admission's own word. |
| liveness doubt | The liveness check's doubt that a worker still answers. The pages also call it a liveness veto. | |
| fallback | Running the filters again when they left no worker: first without the overload check, then without the liveness check too. | A plugin's fallback stage, which answers when the plugin declines or fails. |
| load report | The numbers a worker reports of its load, such as its running and queued requests and its KV use; they are polled from the worker, or pushed by it. | |
| tally of sends | What the host sent each worker since that worker's last load report; a `sent.` name reads it. The pages also say count of sends, or dispatch credit. | |
| preset | A complete policy spec under a name, such as `cache_aware` or `least_load`. | |
| plan | Which roles one decision fills: `single`, `pd-pair` or `epd`. | |
| role | What a worker does for a request: it serves all of it, or its prefill, its decode or its encode part. | |
| phase | The role that one decision is for: `single`, `prefill`, `decode` or `encode`. | |

## In the gateway

[Run Grand Central inside the gateway](run-in-the-gateway.md) has the gateway's four flags.

| Term | What it means | Not to be confused with |
|---|---|---|
| in process | Grand Central running inside the gateway's own program. The pages also say a gateway's own process, and a host's own process for any program that embeds the engine. | A gateway that runs alone, which has no controller. A gateway that decides by itself, which it does under a controller too, for the requests left to it. |
| `--print-policy-spec` | The gateway flag that prints the spec that the routing flags amount to, then exits. | |
| `--check-policy-spec` | The gateway flag that checks the file of `--policy-spec` as startup would, lists each profile's stages on success, then exits. | `--print-policy-spec`, which reads no spec file. |

## As a service

[Run the service](service.md) covers the standalone service, and [Updating a spec](guarantees.md#updating-a-spec) covers a change of its spec.

| Term | What it means | Not to be confused with |
|---|---|---|
| remote mode | Gateways asking a standalone Grand Central service for most decisions. | |
| leader | The one replica of the service that leads: it decides, and it registers the workers that discovery finds. | |
| standby | A replica that follows the leader and can become the leader. | |
| `Busy` | The service's answer that leaves a request to its gateway, which then decides it itself, or keeps it waiting and asks again. | |
| frame | One message on a gRPC stream, such as a gateway's dispatch report. | For a plugin, the time that one call may take: 100 ms by default. |
| control listener | The address on which the service accepts its control calls, such as `RegisterWorker` and `ApplyPolicySpec`; `--control-listen` sets it. Gateways ask for decisions on the gateway listener. | |
| registration | What makes a worker known and gives its facts, such as its labels and its overload thresholds; at the service, a `RegisterWorker` call or discovery registers a worker. | |
| registration key | The URL a worker is registered under, which a gateway dials; each of the service's worker records has its own. | The worker key: the API key with which the service calls the workers it discovers. |
| wires | The protocols a worker serves: HTTP, gRPC or the host-local ZMQ; a worker registers at the service with HTTP or gRPC. The pages also say wire and wire modes. | On the wire, or over the wire: in the messages between a gateway and the service. |
| row | The service's record of one worker. | In the cache stages, one worker's entry in the data given to a decision: what that worker holds of the request's prefix. |
| discovery | A program looking for its workers by itself, through Kubernetes, a file, Slurm or Consul: the gateway does it, and so does a service built with the `discovery` feature. | |
| `--spec-file` | The service flag that names the policy spec as a file that the service watches: it applies a changed file. A service runs with this flag or `--spec-store`, never both. | The gateway's `--policy-spec`, which names the spec file of a gateway that runs Grand Central itself. |
| spec store | A directory in which the service keeps its policy spec, usually the newest eight files; the service's spec calls change it. | |
| push | The service sending its policy spec to a gateway that follows it; the gateway then runs that spec. | |
| `DRY_RUN`, `ENFORCE`, `AUDIT` | The three modes of the call `ApplyPolicySpec`: check the spec only, make it the running spec, or run it as shadows of the running one. | |
| `--identity-as-told` | The service flag that lists the listeners which accept one `x-smg-principal` value as the caller's identity. | |

## Writing a spec

[The policy spec](policy-spec.md) has each field's rules.

| Term | What it means | Not to be confused with |
|---|---|---|
| generation | The spec's number; zero asks the service to number the spec. | |
| view | The spec's block that limits what a decision may read of a request and of a worker: the headers, labels, zones and runtime families a stage may read, among others. | |
| match | A binding's block of fields. Each matches a request by a fact such as its model, prompt size, header, tenant or priority. | In the cache stages, the part of a prompt's prefix that a worker holds. |
| tenant | The caller a request belongs to, under the gateway's own key for that caller. | |
| priority band | The number that bindings, queues, counts and plugins read after the [tenant's cap](policy-spec.md#tenants). | |
| priority scheduler | The gateway's own queue by priority class, turned on with `--priority-scheduler-enabled`. The [spec built from the gateway's flags](run-in-the-gateway.md#what-your-flags-already-mean) carries its caps. | |
| label | A `key` or `key=value` that a worker registers with; a binding can limit its requests to the workers that carry its labels. | A metric's label: a name on its series, such as `policy`. |
| override | A binding's `override: allowed`, which lets a request name its profile in the header `x-smg-policy-profile`. | The gateway's `--routing-key-override` flag, which turns on sticky sessions. |

## Routing by load

[Route by load](route-by-load.md) shows the stages that follow a worker's load.

| Term | What it means | Not to be confused with |
|---|---|---|
| signal | A named value of a worker's report that a spec declares under `signals`, for its stages to read. | On the embedding page, every input of a decision. |
| `has-room` | The soft filter that keeps workers with room: alone, by the host's yes or no for each decode worker; with a rule, by the values it names against a capacity. | |
| requests in flight | The gateway's count of the requests it has out at a worker and that have not ended; a spec reads it as `candidate.in_flight`. | |
| rank | One of the parts of a data-parallel worker; the tally of sends counts each rank by itself, and a signal's `across_ranks` makes one value of a worker's ranks. | |

## Routing by cache

[The built-in stages](stages.md#prefix-affinity) has the cache stages' rules, and [Index](policy-spec.md#index) the settings of a prefix index.

| Term | What it means | Not to be confused with |
|---|---|---|
| holder | A worker that the index or a prediction says holds a part of a prompt's prefix. | On the embedding page, the holder of worker objects: the part of a host that keeps an object for each worker. |
| cache events | What a worker reports of the token blocks its cache holds; the index of cache events keeps, for each block, the workers that hold it. | |
| record of sent prefixes | Grand Central's own record of the prefixes it sent to its workers; `source: predictor` reads this record alone. | |
| index | A model's prefix index, set under `index` by a model pattern: its `kind` is `tree`, the default, or `hash`. The design says tree index and hash index. | Under `source: index`, the index of cache events alone. |
| column | In the cache stages, an entry for every worker a decision may choose: what that worker holds of the request's prefix. Rows cover only the holders, or a sample. | |
| spill rule | The limits `spill.abs` and `spill.rel` of `prefix-affinity`: the stage favors the deepest holders that are within them. The pages also say spill gate. | |
| KV pressure gate | A profile's per-worker limits on active KV occupancy above the coldest reporting worker and on a worker's own occupancy, set by `kv-pressure`; `prefix-affinity` and `warmup-slice` read the gate. | |
| warming worker | A young worker, or one with a thin cache, to which `warmup-slice` gives a share of the misses. | |
| hash ring | A ring on which each key has an owner, then the ring's next members; `consistent-hash` favors the owner, then its successors. | |
| `bounded_load` | The block of `consistent-hash` that sets a load bound, by `factor` and `abs_margin`; a key's owner over the bound can be passed over. | |

## Sessions

[Sessions](policy-spec.md#sessions) has the rule's fields, and [The request's key](policy-spec.md#the-requests-key) the sources of a key.

| Term | What it means | Not to be confused with |
|---|---|---|
| sessions rule | A rule the spec lists by name under `sessions`. A binding names it to pin a key to a worker. Requests with that key follow the pin where they can. | |
| session | A routing key within one model and one phase. | `Session`, a call of the service: it carries a gateway's hello, then its dispatch, completion, release and veto frames. |
| pin | The sessions rule's record of the worker a key goes to; a key keeps two pins at most. | |
| cap | `inflight_cap`: the requests of one key in flight at a worker before the next one is placed again; 2 by default. | A scheduler's `size`, and a queue's: the tickets that may wait at once, which the pages call a cap too. |
| `recovery` | The sessions rule's setting for which pin leads once both of a key's pins are usable again: `original`, the default, or `latest`. | |
| `rule_placed` | For a request that the sessions rule placed by itself: `told`, the default, reports it to the profile's stages like any request, and `untold` leaves out its issue and dispatch. | |
| `manual` | The picker that picks the worker the binding's sessions rule assigns or pins. | The preset `manual`, which places a new routing key at random and then keeps it there. |
| client entry | A routing key source marked `client`: its value places a request that has no session key on a plain ring, and does nothing else. | |
| target entry | A routing key source whose header names a worker by a number, counted from 0 among the workers that can serve the request. The pages also say target source. | |
| `issue_session_id` | The sessions rule's setting that gives a request with no key one of its own: 32 hex digits, passed on to the client. | |

## Trying a change safely

[A shadow profile](policy-spec.md#a-shadow-profile), [A canary profile](policy-spec.md#a-canary-profile) and [An audit](guarantees.md#an-audit) have the rules.

| Term | What it means | Not to be confused with |
|---|---|---|
| shadow | A second profile that decides next to the live one; its decision is only counted. | |
| canary | A second profile that decides a share of a binding's requests; its decision serves the request. | |
| audit | An apply in the mode `AUDIT`: the new spec serves no request, and its profiles run as shadows next to the running spec's bindings. | |
| digest | A `sha256:` digest of a spec's parsed content; an apply can name the current digest as a guard, in `expected_digest`. | |

## Holding requests

[Admissions](policy-spec.md#admissions) names every field, and [the admission step](admission.md) is the design.

| Term | What it means | Not to be confused with |
|---|---|---|
| admission | A hold, a list of rate limits, or both, under a name that bindings point to. | The gateway's own prefill admission: a slot on a prefill worker. |
| hold | An admission's `scheduler`: the queues in which low-priority requests wait while workers are busy. | The gateway's priority scheduler, which is the gateway's own queue by class. |
| held band | A priority band that a queue of the scheduler takes. The page on holding requests calls it a band that may wait. | `held`, the first answer of a request that got a ticket. |
| `queues` | The list of an admission's `scheduler`. A request's priority picks its queue. Each queue sets its wait, cap, and optional `limit_percent` of each worker's ceiling. | The gateway's request queue, `--queue-size`, which stays ahead of the hold. |
| load limit | One check of an admission's `load_limits`: it compares the load of each worker of one pool with that worker's ceiling. | |
| pool | The workers of one side of a plan, for one model. | |
| ceiling | A worker's `limit` under a load limit, less the `headroom_percent` kept free. | |
| overloaded | A worker's state under a load limit once its load reaches its ceiling; a held band's request waits while a pool has no worker with capacity. | Overload, a worker's state by its own thresholds, which the filter `not-overloaded` reads. |
| `reopen_at_percent` | The percent of a worker's ceiling at which an overloaded worker has capacity again; 90 by default. | |
| ticket | A held request's place in the queue. | |
| turn | The moment a held request may go on to its profile. | A step of a `round-robin` rotation, and a suffix that `strip_lineage` takes off a key. |
| `count-only` | The mode of a scheduler or of a rate limit that judges and counts, and holds or refuses nothing; no log line comes at a request. | |
| `enforce` | The mode in which a scheduler also holds, and a rate limit also refuses. | The apply mode `ENFORCE`. |
| `would-hold` | A count under `count-only`: a request of a held band that the load limits would hold. | |
| `share` | The part of each worker's ceiling and of a rate limit's budget that one host may use. | The `share` of `warmup-slice`, its part of the cache misses, and a canary's share of a binding's requests. |

## Rate limits

[The rate limit](rate-limit.md) is the design, and [Admissions](policy-spec.md#admissions) has the fields.

| Term | What it means | Not to be confused with |
|---|---|---|
| rate limit | A budget of requests or tokens a minute, for each tenant or for the admission as a whole. | A worker's ceiling under a load limit: the load at which the worker is overloaded. |
| budget | The amount a rate limit allows; it refills evenly, the whole amount in a minute. | At the service, a request's budget: the time the service is given to decide it. |
| kind of token | A kind a rate limit can budget by itself: uncached input, cached input, input or output. Input is the whole prompt, both parts. | An index's `kind`: `tree` or `hash`. |
| part of the input | Uncached or cached input: a kind that a rate limit charges by an estimate of the cached part. | Input: the whole prompt, charged with no estimate. |
| `shared: true` | Every request of the admission draws on one budget. The default, `shared: false`, gives each tenant its own budget. | `share`, the part of a budget one host may use. |
| true up | To correct a request's charge when the request succeeds: the prompt's true count, plus the answer's tokens. The page on rate limit tenants says that the charge is corrected. | |
| fingerprint | An eight-byte stand-in for a text, such as a tenant's key: Grand Central gets the fingerprint and no text of the key. | |

## Prefill, decode and encode

[Plans](policy-spec.md#plans) has the rules of each plan.

| Term | What it means | Not to be confused with |
|---|---|---|
| prefill | The role of a worker that reads the prompt. | |
| decode | The role of a worker that writes the answer. | |
| encode | The role of a worker that turns an image or other media item into input for the prefill. | |
| side | One role within a plan, with a profile of its own. | |
| pair | A prefill worker and a decode worker that serve one request together; the pages also call such a request a pair. | |
| KV handoff | In a pair, the passing of a request's KV cache from the prefill worker to the decode worker; `pairing` sets how strictly the two workers' facts for it must agree. | |
| pairing | How strictly a prefill pairs with a decode, set by `plans.pd-pair.pairing`: `off`, `lenient`, the default, or `strict`. | |
| `after-prefill` | The value of `plans.pd-pair.decode` under which a pair's decode can be decided again once its prefill has answered; the default is `with-prefill`. | |

## When a part fails

[Decisions and refusals](guarantees.md#decisions-and-refusals) and [Run the service](service.md) have the rules, and [Explain and metrics](metrics.md) the counts.

| Term | What it means | Not to be confused with |
|---|---|---|
| fault | A panic that Grand Central caught and counted, in `smg_policy_faults_total`: a decision's, an event's or an upkeep step's. | |
| circuit breaker | A switch that repeated failures open on a worker; `healthy` then keeps that worker out. The service's breaker opens for 60 seconds after ten failures in a row. | Each gateway's own breaker, with its own settings. |
| veto | Something that keeps a worker out of a decision: the overload veto, a liveness veto, or the veto a gateway sends the service while its own breaker is open. | |
| unproven worker list | A leader's worker list that began empty. Until workers register and it stops changing, at most 120 seconds, gateways that kept an older list get `Busy` and decide requests themselves. | |
| `again` | The mark on a request that a gateway sends again because its stream ended before the answer came. It ends the earlier lease where that still waits for dispatch. | |

## What a host supports

[What a host says on its catalog](extending.md#what-a-host-says-on-its-catalog) lists what a catalog can declare.

| Term | What it means | Not to be confused with |
|---|---|---|
| not in this build | The validator's refusal of a field that the host running the spec does not support. | |
| stage catalog | The list of stages a host offers: the built-in ones and those it registers. It also declares what the host supports, which decides whether some spec fields are accepted. | |

## In the design

[The design](design.md) uses these words, beside the ones above.

| Term | What it means | Not to be confused with |
|---|---|---|
| load guard | The gateway's guard of one request on its worker (`WorkerLoadGuard`): every route keeps it for as long as the request is on that worker. | |
| sheet | A file of recorded lines: for one set of workers and one request, the answer classic's code gave. A recorder, an ignored test beside that code, writes it. | |
| shed word | A binding's `overload.shed_when_all_vetoed` setting. Where the overload veto refuses every usable worker, `true` sheds the request and `false` falls back to one, the default. Such a binding sheds, or steers. | |
| held document | For a binding that says `override: allowed`: the document with that binding's profile written as a profile a request can name. The engine holds one for each such profile. | |
| list's cell | A cell the host keeps beside each worker list it publishes, and lends with the list: the engine makes its value for the list there at the list's first ask. | |
| route's rule | A test a host's route states with a request: whether a worker can take it, by what the route alone knows. The engine asks it of its pick. | |
| placement map | Under a hash index, a model's map its host keeps in the trees' place and lends to a single request. Each sweep drops placements older than the entry's `ttl_s` seconds. | |
| session table | The engine's table of the pins of every key a sessions rule placed: one table for the engine's life. | |
| hard demand | What a request needs of the worker that takes it, such as its runtime, vision or a context window: a worker that fails one does not take the request. | |
| claim | The pin a decision writes for a key that had no pin to follow. | |
| term | The number a replica leads under: each take of the leader's lease stands at a term above every term its election read or was told. | |
| pages of a hello | The `HelloPage` frames a gateway sends behind its `Hello`: they list the leases and the session pins the gateway holds, for a controller to restore. | |
| reference client | The crate's own client of the service (`src/service/client.rs`). The design calls its link to a controller the reference link. | |
| presence sweep | A controller's pass over its table of gateways, once a second: a tenth of a gateway's grace after a disconnect. The engine's upkeep runs at each pass. | |
| lease event | A lease's issue, or what its host says of it after: `Dispatched`, the request was sent; `Completed`, a side ended; `Released`, it was given up before completion. | |
