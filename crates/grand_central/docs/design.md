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

A policy document says how workers are chosen.
It has a generation number.
A new document replaces the old one whole, under a number above the old one's.

### 3.1 Its shape

```rust
// document/spec.rs
pub struct PolicySpec {
    pub api_version: String,                     // always "smg.policy/v1"
    pub generation: u64,                         // the document's number
    // (one private field reads a `kind` line only to refuse it; a `kind` with no value reads as left out)
    pub view: ViewSpec,                          // what a decision may read beyond the basic facts
    pub index: BTreeMap<String, IndexSpec>,      // settings of the record of sent prefixes, by model
    pub signals: BTreeMap<String, SignalSpec>,   // named values of a worker's report that stages read
    pub plugins: BTreeMap<String, NamedPlugin>,  // the loaded plugins the profiles name: section 12
    pub profiles: BTreeMap<String, ProfileSpec>, // the profiles (required, as `apiVersion` is)
    pub plans: PlansSpec,                        // rules of the prefill-decode plan
    pub bindings: Vec<BindingSpec>,              // in order; the first match wins; an empty
                                                 // list binds a lone profile under the `single`
                                                 // plan alone, and is refused beside several
                                                 // profiles
    pub explain: ExplainSpec,                    // which decisions are kept to be explained:
                                                 // every Nth
}

pub struct ProfileSpec {
    pub filter: Vec<FilterSpec>,  // the filters, in order: each removes workers
    pub score: Vec<ScoreSpec>,    // the scorers, each with a weight
    pub pick: PickSpec,           // exactly one picker
    pub sent_ttl_ms: Option<u32>, // how long a send stays in the count of sends the profile reads
    pub sent_report_delay_ms: Option<u32>, // how long behind a dispatch a load report ends its count
}

pub struct BindingSpec {
    pub matcher: Match,                      // which requests the binding takes (written `match`)
    pub profile: Option<String>,             // the profile of a single decision
    pub plan: Option<PlanName>,              // `single` (default), `pd-pair` or `epd`
    pub profiles: BTreeMap<String, String>,  // a profile for each side of a pair
    pub overload: Option<OverloadSpec>,      // the overload switch and shed word of these workers
    pub routing_key: Option<RoutingKeySpec>, // where a request's routing key is read from
    pub sessions: Option<SessionsSpec>,      // sticky sessions
    pub shadow: Option<ShadowSpec>,          // a second profile run for comparison only
    pub canary: Option<CanarySpec>,          // a second profile that decides a share of the requests
    pub profile_override: Override,          // whether a request may name its profile (`override`)
    // an admission switched on runs in an SMG gateway, in the standalone service and in a host
    // that links the library, under `enforce` where the host holds requests, as a gateway whose
    // priority scheduler is off does; a canary this build does not decide is refused: section 14
}

pub struct Match {
    pub model: String,     // an exact id, `prefix*`, `*suffix` or `*`
    pub phase: Vec<Phase>, // single, prefill, decode, encode; empty covers every phase
    // The five fields that read a fact of the request (section 14):
    pub prompt_tokens: Option<Bounds<u32>>, // the prompt's size, a closed range
    // its estimated uncached tokens, a closed range, where the host's engine takes the estimate
    pub uncached_tokens: Option<Bounds<u32>>,
    pub tenant: Option<String>,             // the request's tenant, under a host that states it
    pub priority: Option<Bounds<i32>>,      // its priority band, a closed range, under such a host
    pub header: Option<HeaderMatch>,        // a header of the view: present, or one value of it
    // No fact of a request: the labels of the view a worker must carry to take the binding's
    // requests, under a host whose catalog says that it holds them (below)
    pub labels: Vec<String>,
}
```

A binding matches a request by its model and its phase.
The first match in document order wins.
A binding may list labels of the view in its match (`match.labels`).
They choose no request: the binding takes the requests its other fields take.
The engine over worker lists holds each one to the workers whose rows carry every label, as places of the request (`Constraints::places`), behind the one call the function that decides a made single request makes and ahead of every way that decision runs (`engine/in_process/binding_labels.rs`).
Such a request is made, but for one place.
A binding that asks nothing but its labels is decided by one pick where the call that places a request states it (`InProcess::place`), under four of the crate's own pickers.
Under round robin the pick is the next turn of the list's cut, a rotation that a whole decision held to those workers turns too while it keeps them all.
A turn that lands on a worker out of service is left to a pass over the cut.
Under `passthrough` the pick is the cut's first worker that is eligible, the one a whole decision held to the cut names.
Under `random`, and under `best` where no scorer orders the rows, it is a draw among the cut's workers, eight draws at the most: a uniform draw over the eligible ones, as that whole decision draws.
The pick draws from the calling thread's own sequence and the decision from the request's seed, and a pick names no alternate.
A pick whose draws all land on workers out of service leaves the request to be made.
The builder that made the pickers says which kind a profile's picker is, in one word (`OwnPicker`): a host's own picker of any name is never asked over a cut.
The pick keeps no record, so a document that keeps a sample or takes a word on a lease has the request made.
A host's own maker makes its request too, as before, and so does the standalone service, which decides each frame whole.
A list asks the labels' word of a request where a binding its model's requests can take lists a label, and of no other (`Engine::holds_labels_for`).
A list cuts the places of each binding's mask once (`PoolRecords::carrying_among`).
A request none of whose workers carries the labels is shed with no endpoint under `binding-labels`, and no later binding is tried.
A pair and an encode request are held a list at a time, where each is decided over its worker lists (`PairLists::decide_sides`, `EncodeLists::decide_over`).
The places of each side are cut to the workers of its list that carry the labels, and the request's hard demand is judged among the workers they left.
A list the labels leave nobody sheds the request under `binding-labels` for its side: the prefills' first, then the decodes', then the encoders', whose shed names no side.
A request with no item reads no encoder.
A draw asks about any worker of its list, so the pair of a labelled binding is asked by no draw (`Engine::hold_to_labels`).
A labelled pair whose decode's side alone reads a number counts it among the decodes its host lent, whatever their labels, and takes the decode it reaches only where that decode carries them (`Constraints::counted`).
A number that reaches another sheds the pair under `target-worker`, for the decodes.
The validator takes the field under every plan, over a catalog that says its host holds labels (`StageRegistry::holding_labels`): the stock controller's and the SMG gateway's.
A binding that says `override: allowed` lets a request name the profile that decides it.
The validator takes the word in the build of a host that says it hands names (`StageRegistry::naming_profiles`), and refuses it in any other.
For each profile the binding could name, the engine holds the document with that binding's profile written as that one, over the same stage objects and the same session table.
A request that names the profile is decided under it (`InProcess::place_overriding`), so every step of its decision reads one profile.
`InProcess::place` reads none of it.
One name speaks for both sides of a pair.
The held document writes the name on the binding's prefill side and on its decode side, and the encode side of `epd` stays the binding's.
So a request that names one side's profile is decided by it on both, and none names one side alone.
A pair is decided more than once, so its placement keeps the name, by the name's number in the process.
A decode decided again is decided under the document that the one in force at that call holds for the name.
Behind a document whose binding cannot take the name, that call is declined under `profile-override`.
The name of the binding's own profile is kept too: a document put in force between the two calls may write another profile on that binding, and the decode decided again then goes by the profile the pair named, as a controller decides its decode call.
A host that asks a controller hands the name with `InProcess::place_asked_overriding`.
The frame states it (`DecideRequest.named_profile`) over a session of protocol 3.
A pair's decode call states it again, by the number its placement kept.
The controller decides a named frame under the document its engine holds for the name.
A host reads the name from a header of its own naming by one call of the engine (`InProcess::named_profile`): an SMG gateway names the request header `x-smg-policy-profile`.
The call reads the header under a document that says the word, and under no other (`InProcess::takes_profile_names`).
It hands a value longer than a frame carries on as the name of no profile, so the host's own engine and its controller answer such a request alike.
A named request reads what its profile reads.
So for such a binding the engine's `needs_for`, `needs_for_phase` and `needs_rows` hold every profile's needs.
Under a document a binding of which states a fact of the request, the binding a name stands in is the one that takes the request.
The call asks the model first.
Where no one binding answers for the model, it finds the binding by what a match reads of the request: the prompt's size, the tenant, the priority band and the headers the view shows.
It makes no request for that.
It looks only under a document a binding of which says the word: under any other the name is ignored, and the call decides as it does for a request that names none.
The decision finds the same binding again under the held document: the two documents differ in that binding's profile alone, and no field of a match reads a word a profile makes.
A `pd-pair` binding or an `epd` binding of such a document can say the word too.
A held document writes the name on that one binding's two sides, and the bindings one model's requests can take may name a decode profile each.
Beside a pair's canary the word stands too: a held document writes no canary on its binding, so no canary draws a request that names another profile.
A sessions rule that says `issue_session_id` has a request that brings no key issued one.
The id is one more source of the binding's key, read behind its own under a name no request header bears: `ISSUED_SESSION`, a colon and the header the id comes back under, as in `:session:x-session-id`.
An issued key names that source.
A host that issues ids lends each request a value (`engine::IssuedSession`, in `PlaceRequest::issued_session`).
The engine asks it under that name alone, and it answers an id derived of the host's own id of the request.
The rule pins the id as it pins any key.
A request that is lent no value holds none under the name.
The id is no draw: one own id is one session id at every call.
The validator takes the word in the build of a host that says it issues ids (`StageRegistry::issuing_session_ids`), and refuses it in any other.
There it refuses the word beside a rule with no expiry (`ttl_s: 4294967295`): the pin of an id that never comes back would not leave the table.
An SMG gateway says that it issues ids.
The stock controller says so by its clients' word: it issues none, and a frame states the issued id as its request's key.
The engine walks the bindings of a document where `WALKED_ID_BINDINGS` of them or fewer name an id.
Of any other it keeps a table of the ids its bindings name: a request's id finds its own bindings there.
The engine then reads those bindings and the patterns' alone, in document order, up to the first that matches.

A binding may also state a fact of the request: the prompt's size (`prompt_tokens`), its estimated uncached tokens (`uncached_tokens`), the tenant, the priority band or a header.
It then takes a request where every field it states holds, and the first binding that takes a request decides it.
The estimate is matched under a host whose engine takes it: the placing calls do, and their sum says so (`StageRegistry::asking_by_placing_calls`).
The call that places a request takes one estimate for the match, where the request's facts are first stated (`Made::held_blocks`).
It is the prompt's size less the deepest prefix that a worker of the request's list holds by the model's index of cache events (`overlap::deepest_held`).
A pair's list is its prefill list: a prefill computes the prompt, and no decode is asked.
The facts state that prefix as a count of blocks, in the two bytes they had spare, and the match reads the estimate off it (`RequestFacts::uncached_tokens`).
The count is kept with the call's hashes of the prompt, so a match that found its binding by it finds that binding at every later statement of the request.
A ticket that an admission holds the request on keeps the count too, in the engine's file of tickets, from its issue to its end (`Tickets::held_blocks`).
The call that places the request again with its ticket states that count and asks no list, so it finds the binding whose admission issued the ticket.
A pair's lease keeps the count while the pair's decode stands chosen (`DecisionGuard::held_blocks`).
The decode decided again states that count and asks no list, so its decision finds the binding that the pair's first decision found.
Such a document hashes every prompt whole, and none of its requests is picked or drawn ahead of its making.
A tenant is compared by its fingerprint, and by its text where the request holds the text.
A header is found by its place in `view.headers`.
A tenant and a band are matched under a host whose stage catalog says it states that fact (`StageRegistry::stating_tenants`, `StageRegistry::stating_priorities`).
Over any other catalog the field is refused as not in this build: such a binding would take no request there.
The standalone controller says both of itself, over every catalog it is bound over: a decision there takes the two off its client's frame, and it checks no caller.
A frame that states no tenant is of none, and one that states no band is in band 0.

The engine of a document that states such a field keeps a table with no place in it.
Each lookup misses that table, as the lookup of a model no binding names does, and the miss reads the bindings in document order with the request's facts.
A lookup that finds its binding under any other document runs none of that, so such a document pays nothing for the fields.
A host also asks some things of a model alone.
They are answered where one binding takes the model's every request.
Where the model's first binding states such a field, `needs_for` answers the union over the bindings its requests can take, and `place_for` says that no pick alone decides the place.
A question about who holds a prompt (`affinity_rows_cap`, `warm_up_rule_for`) answers there for the first profile among those bindings that reads holders.
The validator leaves a model's requests one such profile, or several that are named the same rows.
Over the catalog of a host that asks by the placing calls it takes two that read rows of their own too: that host keeps a table of holders for each, and these questions answer for the first.

A binding of the `pd-pair` plan or of the `epd` plan may state the prompt's size or a header, in a host's own process and through a served controller.
A pair's first decision finds its binding by the request's facts, as a single request's does.
So does an encode request's decision, which places its items and its pair under that one binding.

The document's check holds the bindings one model's requests can take to one plan.
Under a plan of several sides it holds them to one overload block too.
A binding that differs is refused by the differing field's path, with the binding it differs from.

Under either plan the decode profiles of two bindings may differ, beside a canary too.
Each of a pair's decisions runs the decode profile of its request's own binding.
What a host asks of the model's decode side ahead of a request is answered for all of them: the union of what each one's decode profile reads (`Engine::needs_for`).
So a decode worker's cache events are followed where one of those profiles reads the index, a prompt's overlap is made where one reads it, and the signal cells and the rows of vetoes are kept where one reads them.
A decision whose own profile reads less is handed those rows and reads none of them.
Bindings that name one decode profile are answered as before.

Under the `epd` plan the encode profiles of two bindings may differ too.
An encode request's pass places each item by the encode profile of its request's own binding.
What a host feeds the model's encoders ahead of a request is answered for all of them, as for the decode side.

Under either plan the labels of two such bindings may differ too.
Each of a pair's decisions holds its sides to the labels of its request's own binding, and an encode request's holds its three lists to them.
A decode decided after its prefill is held to the labels of the binding that its own request takes, and to the first's where none takes it.
The bindings of one admission that is on state the same labels all the same.

So the first of those bindings answers what is asked of a pair's model alone: whether a phase is a side of a pair.
A pair's decode side is labelled by the decode profile of the binding its request takes.
A decode decided after its prefill finds the binding its request takes, as the pair's first decision does.
Where none of them takes that request, the first decides: the prefill has run.
A served controller finds a pair's binding by the request as well, and an encode request's: each frame states the request's facts.
It keeps a pair's record and its decode call's each under the binding its own frame's facts resolve to.

A `pd-pair` binding's `canary` stands beside such a field.
Each binding's canary takes its own pairs at their first decision.
A later decode follows what its pair says.
A pair a canary took reads the canary of the binding its own request finds, and that binding's own decode profile where it names none.
The canaries of two such bindings may name a decode profile each: a later decode of such a pair runs the canary's profile of the binding its own call's request finds.
A call that states the facts its pair's first decision read finds that decision's binding, and so the canary that took the pair.
Such a pair's decode side is labelled by the decode profile of the canary of the binding its request takes.
Beside a canary two such bindings may name a decode profile each of their own too.
The engine's own two decode entries hold no pair: they find their binding by the later call's request and ask its canary again.

A `pd-pair` binding's shadow stands beside such a field, by side, and so does an `epd` binding's.
A pair's sides ask the shadows of the binding its request takes, and each word is counted under that binding's place.
An encode request's pair asks the same way, right behind its pass.
A decode decided after its prefill asks the decode side's shadow of the binding its own call's request takes, as the call finds its decode profile.
Where none of them takes that request, it asks the shadow of the first, which the call runs under.
Each of those decisions hands its sides' shadows the place of the binding it ran under: no lookup stands beside the decision's own, under any document.
A side's shadow that reads who holds a prompt is refused there, and so is one that reads the hash ring, each at the side's own path under the binding's `shadow` and in words that name the binding's plan.

Every host refuses a side that reads who holds a prompt beside such a field, on a binding of either plan.
A routing key stands there on a binding of either plan, under a host that keys a request by the request's own binding: each of a pair's two decisions reads the key off the sources of the binding its own request takes, and an encode request's pass reads it so too, for its pair's sides alone: an item's own key picks its encoder.
An `epd` binding's `canary` is refused there too: no encode request's pair is decided under one beside such a field yet.
A side whose profile reads the hash ring is refused there on a binding that names a canary, the binding's own side and its canary's: no case of this build holds a ring side on such a binding.
On a binding that names no canary such a side is taken, beside another binding's canary too: what answers the ring's question for such a model names the model's first such profile on a side too, a pair's decode side among them, or, where the model's bindings read the ring by two rules, such a profile of the request's own binding.
A pair that other canary took walks the ring where its decode is decided again under such a binding.
`override: allowed` is taken there on a binding of either plan, beside a pair's canary too: the profile a request names decides both sides of its pair.

A binding of either plan matches by a tenant or a band under a host that states that fact, as a binding of one profile does.
A sessions rule stands on a binding of either plan: each of a pair's decisions reads the rule of the binding its request takes, and so does an encode request's pass.
A host that keys a request by its own binding takes rules of two keys there, and any other host holds a model's bindings of either plan to one key.

### 3.2 Two documents

The default policy, `cache_aware`, as a document:

```yaml
apiVersion: smg.policy/v1
generation: 1
profiles:
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load
    pick:
      best: { sample: 16 }
bindings:
  - match: { model: "*" }
    profile: cache_aware
```

A prefill-decode pair with round robin on both sides:

```yaml
apiVersion: smg.policy/v1
generation: 1
profiles:
  prefill:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score: []
    pick: round-robin
  decode:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: []
    pick: round-robin
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profiles: { prefill: prefill, decode: decode }
```

### 3.3 From routing flags to a document

A user who never writes a document still gets one.
The crate turns the routing settings into the document they mean.
The settings include the policy name and its options, the mode, the overload switch and shed word, and the sticky-session options.

```text
routing settings ──> RoutingSettings::policy_document() ──> PolicySpec ──> validate ──> AppliedSpec
                     (document/routing_settings.rs, a pure function)
```

Each of the ten policy names has a preset.
The presets are in `policies/<name>.rs`, and section 7 lists them.
A preset also writes what its binding needs: a routing-key policy gets its key sources, and `manual` gets its sessions rule.

The mode and the gateway decide what the document binds:

| Gateway | Mode | What the document binds |
|---|---|---|
| one router | single workers | one profile, bound to every model |
| one router | prefill-decode, over HTTP | two profiles under one pair binding, over the prefill and decode phases; behind it, the main policy's profile, bound to every other request |
| one router | prefill-decode, over gRPC or ZMQ | the pair binding alone |
| one router | encode-prefill-decode | three profiles under one binding of the `epd` plan, and no single request |
| many routers | single workers, or prefill-decode | three profiles under one binding of the `epd` plan, over the encode, prefill and decode phases, the encode side under `consistent_hashing`; behind it, the main policy's profile for every other request |
| many routers | encode-prefill-decode | three profiles under one binding of the `epd` plan, over the encode, prefill and decode phases; behind it, the main policy's profile, bound to every other request |

A gateway of many routers serves pairs and single workers, however it reaches them, so its document binds both.
It also mounts its three-sided router in every mode, and a model with an encode pool goes to it.
So the first binding plans an encode side beside the pair's two.
Where that plan of three sides has no document, the settings say what they said before it, and an encode request meets no binding with an encode side.

A value the document holds once for every side is among the settings that do so, as a cache block size, where a pair mode's main policy names another than the pair's sides.
The sticky override is not.
Its rule stands on the binding of three sides, where it places the pair's two sides, each by its own session, and no item: the gateway's routers share one sticky map, which pins a key a role at a time and has no role for an encoder.
The binding of every other request holds the rule too, where the override places its requests.
The encode mode's own binding holds it the same way, so a gateway in that mode starts under the override.

Where the controller's check refuses the document of three sides, the pair binding stands ahead of the binding of every other request, each with the rule.
Where the check refuses that document too, the mode's own binding stands alone, and in a pair mode a single request is then refused.
The override's rule reads no block: the document keeps under it the one size it has without it.

The manual policy on a pair's two sides runs under the `epd` plan: its sessions rule places the pair, and an item goes to its encoder by its side's policy.
On one side of the two it runs under that plan too: the rule names that side, and the other side is its own policy's.
Beside a main policy the sticky override places, the manual pair keeps that plan under its own rule, and the main policy's binding behind it takes the override's rule.
The override's header list then holds the routing key header, or the settings are refused by that setting's name, as they were.

In a gateway of one router the second binding of a prefill-decode mode is there for one request, the token count.
Over HTTP the gateway still places it as a single request, on one prefill worker, and classic places it by the model's policy, which is the main policy unless a worker's label names another (below).
Over gRPC or ZMQ the mode counts with no worker, as the encode mode does, so the document binds no single request.
The settings state how the gateway reaches its workers.

The document plans the mode's own sides alone, with no single request, in other cases too.
Among them:

- The main policy states a setting that no document says.

- Asked by a host that lends no ring (below), the settings of one router and of the encode mode of many routers: a policy of one of the two families (the mode's own sides, the single requests) names a block size and a policy of the other places by a prefix ring whose key that size would end at another token.
  The ring's depth, or a cache boundary of the view, then does not end on a whole block of the size (blocks of 48 or 100 under a depth of 256 tokens), holds no such block (blocks of 512), or holds more of them than a request carries.
  Beside a size that each of those depths ends on (8, 32 or 64 under 256 tokens) the ring counts its key in that size, and the document binds both families.
  A gateway lends its ring, and leaves no family out for a ring's sake.

- In the encode mode of many routers, the controller's check refuses the document of both families, whatever it refuses.
  Under a host that lends no ring one such main policy places by a prefix ring the view carries no block for: its depth, or any cache boundary of the view, holds no whole block of the view's size or more blocks than a request carries.
  The mode's own document is checked where it is applied, and its refusal still ends a start: sides that state no policy run the main one, except an encode side, which is placed by consistent hashing.

A request of the family left out is then refused: the token count in a gateway of one router, each single request in a gateway of many routers.

The settings say which families a document leaves out, and why (`RoutingSettings::left_out`).
The call takes the document in force and answers one record a cause (`LeftOut`).
A record names its families by the narrowest plan that binds each: `single`, `pd-pair` or `epd`.
It carries the refusal of the plan the settings passed over, the last that binds them.
Plans passed over for equal refusals share one record, so a refusal is said once.
Whether a document binds a family is the engine's rule, read off the bindings by phase, so a binding of the `epd` plan binds pairs too.
No model is read: a family the document binds for some models alone is not named.
Under a supplied document a record carries no refusal.

A prefix ring names no block size, and the view's default is 16 tokens.
A ring of fewer tokens has no key in that size, so the controller's check refuses its stage, while the gateway's own policy keys a prompt by that many tokens.
Where no policy of the document names a size, the settings name one for such a ring: the largest size that every ring's depth and every cache boundary ends on a whole block of.
One flag gives every ring its depth, so `--prefix-token-count 8` says `view.block_size: 8`, and a request carries one block.
A controller keeps its own prefix ring and reads a key in the request's blocks, hashed by the size its model's workers state.
A size above the ring's depth leaves no key, and the next stage places it.
The settings name the size only where each of those depths holds no more blocks of it than a request carries (`view.max_block_hashes`, 256 at every size).
Past that they write the document they wrote, and the check refuses it as it did.
A size a policy names is never turned: beside `cache_aware` a ring under one block stands as it stood, and the size's own flag at the ring's depth (`--block-size 8`) binds both.

A host that lends its ring to every request a ring places says so in its stage catalog (`StageRegistry::lending_rings`).
A lent ring keys a prompt by its head, cut in tokens, and reads no block.
So over that catalog the check holds a prefix ring to no block, in its depth or in a cache boundary, where the lent ring places the ring's profile.
It places a profile whose scorers read a ring at one depth and which no binding names as a shadow.
Any other profile keys by its own blocks, and the check holds its rings to them as it does over any catalog.
The settings write one ring a profile at most and name no shadow.
So they write a prefix ring beside any block size, and both families are bound.
A gateway says the word at the one place that makes its catalog.
Every document it checks is checked over that catalog: its start's, a worker label's and the launcher's print.
It lends the ring on every road to the engine: a single request, a pair, three sides, a later attempt and a decode asked again.
A library host that says no word is answered as it was, and so is a controller, which keeps its own prefix ring.

The print is therefore a gateway's own document.
A controller's check refuses a ring of it whose depth holds no whole block of the size: 256 tokens under `--block-size 512`.
It keys short a ring whose depth ends on no whole block: under `--block-size 100` the key ends at token 200.
A depth of whole blocks of the size suits both hosts.

The word has a price where it is not kept.
A request that comes with no ring is placed on the stage's own ring, which counts in blocks.
Under a depth that holds no whole block it has no key, and the profile's next stage places it.
The engine lends a shadow the ring by its live profile's word alone: beside a live profile that reads the ring by another place, a shadow is placed on its own ring.
So the check holds a shadow's ring to whole blocks, by the shadow's name alone.
It compares no two profiles: a shadow at its live profile's own depth is held too, though the engine would lend it the ring.

A user may supply a document instead.
Both launchers refuse beside it, by name, each routing flag that the document replaces.
The command line refuses such a flag where it was typed, even at its default value.
The Python launcher cannot tell whether a flag was typed, and refuses one that is off its default.
A configuration built by hand is compared instead.
The document is accepted when the routing settings say the same document or say nothing.
Otherwise the start is refused, and the error names the first difference.
A start that turns on `grouped_dp_sticky` beside a supplied document is refused whatever the document says: the pin reads the gateway's own key, which the document's key sources need not be.
A gateway's start also refuses a supplied document whose bindings differ in an overload word, and one whose overload block is on where the gateway states neither threshold (decision 10).
A supplied document that binds no single request refuses each single request, in any gateway.
For a prefill-decode mode of one router over HTTP that is the token count.

**`--selection-temperature`.**
Where the flag is above zero, the settings write it as the `temperature` of the `cache_aware` profile's `prefix-affinity` stage, and the preset's picker stays.
The stage then draws as classic does (`model_gateway/src/policies/cost/default.rs`).
The draw weighs every holder, as classic reads each one under a temperature.
The stage says so (`Scorer::weighs_every_holder`), and its profile keeps its sample and is named every holder.
A request that no more workers hold than the sample is decided over the rows drawn and each holder, as classic reads its sample and each holder.
A request that more workers hold reads the pool whole: there a holder costs less than behind a draw.
Classic tempers the overlap alone, among the workers that hold the request's prefix.
A holder weighs `exp((held - deepest) / (spread * temperature))` by the blocks it holds, where the spread is the deepest match less the shallowest.

The holder drawn names its match.
Every holder of that match stands first under the spill gate, and the load settles among them with no draw.
Holders of one match are one group, and a tree's match names one group, so nothing is drawn there.
Under a `decay`, `held` is the decayed match, as classic's effective score is.

The stage draws from the request's seed and the holder's id, so a decision replays.
Classic draws from a generator of its thread.
Classic's recorded rows under a temperature replay through the stage share for share (`tests/classic/sheets/cache_aware.json`).
The `best-with-temperature` picker is another rule: it tempers the combined score over every row the filters keep, so the load is drawn too (section 3.5).

**`--overlap-decay`.**
Where the flag is above zero, the settings write it as the `decay` of that stage under the tree index.
Beside `--cache-index hash` they write none: classic's hash decision reads no decay there (`select_worker_hash`), and picks among a boundary's holders by expected wait.
A holder's match is then divided by one plus the decay times its backlog.
The backlog is the holder's waiting uncached tokens above the least among the holders that report, in blocks, over the request's blocks.
It is classic's division, in its order of operations (`apply_overlap_decay`, `model_gateway/src/policies/cache_aware.rs`).
The holders of the highest decayed match lead, and a holder with no report is not decayed.
A decay weighs every holder, as classic decays each one: under it too the stage says so, and its profile is named every holder beside its sample.
Classic's recorded rows under a decay replay through the stage (`tests/classic/sheets/cache_aware.json`).

**A worker's `policy` label [partly].**
With the classic policies a registration can name its model's policy.
Under the engine the gateway follows the label where its document is built from the routing settings.

The document's builder takes the label, and the engine's table of the workers' labels puts the document the gateway builds in force on the running engine (`engine/in_process/policy_labels.rs`, the gateway's host of it in `model_gateway/src/policies/labels.rs`).
A document put in force keeps the stages of a profile that did not change.
What stays different from classic is named below, where it stands.

What classic does: the registry builds a model's policy at the registration that finds the model with none, from that worker's `policy` label, for the worker's primary model.
Where two such registrations overlap, the policy inserted last stands.
The model keeps the policy until the last of the gateway's own workers for it has left, and the label of a worker registered meanwhile changes nothing (`PolicyRegistry::on_worker_added` and `on_model_unserved`, `model_gateway/src/policies/registry.rs`).
A worker of any role names the policy this way.
The policy so named places the model's single requests: on its regular workers, and the token count of a prefill-decode mode over HTTP on a prefill worker.
A pair's and an encode request's workers are placed by their side's policy.
A label names a policy in any letter case, with all its underscores or with none.
A label that names the default policy's own type takes the settings' options, any other name takes that policy's defaults, and an unknown name leaves the default.

What is built: the label is one more input of the document built from the routing settings (`RoutingSettings::policy_document_with_labels`).
The call takes each labelled model's id with the name of its policy.
A label adds a binding of that model's single requests, ahead of the binding of every model (section 5.6, step 4).
Where the document binds no single request, a label adds no binding, and the model's single requests stay refused.

Each labelled model is bound to a profile of its own, as classic builds a policy object for each such model.
The profile is named for the label's policy and the model's id, with a colon between them (`RoutingSettings::label_profile`).
No policy's name holds a colon, so the first colon parts the two.
So a stage that keeps a history of its own keeps one for each labelled model.
Two stock stages keep one: the count round robin draws a new list's start from, and the warm-up's counts of misses and hits with its shallow mark.

The default policy's own type gives the labelled model the main profile's text under its own name, with the options the settings state.
Any other name gives the binding the settings would write for a single request under that policy.
The policy stands at the defaults classic builds it with by name (`PolicySettings::of_label`).
A model with no label shares the main profile, as classic's default policy object is shared.

A label whose binding the document cannot hold beside the settings' own is refused by its model and its policy.
The call then answers no document: its host leaves that label out and calls again, and the other labels build without it.
A label that names another policy for a model whose id is empty or holds a `*` is refused the same way.
A binding reads a `*` at its start or its end as a pattern, and the document refuses one anywhere else.

Classic keeps a model's policy under the id as written, so there such a model follows its label.
Under the default policy's own name such an id refuses nothing: the label adds no binding, and the model runs the main profile.

A profile for each labelled model has a cost.
Its stages are built at each apply and compared with the standing ones.
An apply also finds, once for each such profile, the profile that places its model's single requests (below).
The document holds 65,535 profiles at most.
A label whose profile would be one more is refused by its model and its policy, as a label past the view's bound of headers is.

What the gateway does: it hands the builder its labels by classic's rule.
The registration that finds the model with none decides, whatever its worker's role, and so does one that states no label.
The binding leaves with the model's last worker, the name is resolved as classic resolves it, and an unknown name adds no binding.
A label the builder or the validation refuses fails alone: the document in force stays, and the registration is answered with a warning.
Such a label is not tried again while the model is served.

The gateway asks the crate for a labelled model's profile name and spells the rule nowhere.
It counts a single request the engine places, and names that request's traced row, under the label of the profile that picked.

The engine labels a labelled model's profile by its policy.
Such a profile is named for a preset and a model's id, which is not empty, and the document binds that model's single requests to it.
Every other profile is labelled by its name.
So a label adds no value to the selection metric's `policy` label, and the engine keeps no name for a model's id.
A supplied document that writes such a profile is labelled the same way.

The gateway then puts the new document in force on the running engine, under the next generation number.
It stores again the two answers it keeps of the document in force: the text questions' and a pair's.
Where the document it built says what the standing one says, it puts none in force.

Behind each document it puts in force it publishes its worker lists again (`WorkerRegistry::publish_again`, `crates/worker/src/registry.rs`).
Each list then stands beside an empty cell and keeps no value for each label that came and went (section 5.2).
The request that asks a list first pays the list's fill, as behind a membership change.

The registry's list of no workers, which a request for a model no worker serves reads, is built once and is not published again.
The gateway lends it with a cell of the request's own, so no value is kept beside it: the value made for such a request falls with the request.

The trees the engine is lent have one owner: a token tree and a string tree for each model, and a token tree for each side of a model's pair.
Its code stands in this crate (`engine/in_process/lent_trees.rs`).
The gateway makes it, holds it and lends through it, and the engine holds nothing of it.
It is made where a document put in force first reads sent prefixes: at the start, or behind a worker's label.
Where the start's document read them already, the owner stands, and a model that a later label makes `cache_aware` is handed its trees by it.
Where that label's document is the first to read them, the owner is made there.

Either way the model is decided inside its lent trees, as classic builds that model's trees at its registration.
The engine reads them where it next builds the model's table.
The gateway takes the size and the sweep interval of a model's trees from the model's `index` entry of the document in force when the tree is first asked.
It lends a single request its model's two trees.
It lends each side of a pair a token tree of the side's own: one of the prompts sent to the model's prefills, one of those sent to its decodes.
A side's tree stands in the model's store, is made at the side's first ask, and is held to the model's size on its own.
A side is lent no string tree.
Under a hash index the same owner keeps a model's placement map in its trees' place, by the entry's lifetime and cadence, and lends it to a single request alone.

A document put in force keeps the stages of a profile that did not change, under the rules of section 5.1.
Its name and its own block stand in both documents, and the document's `signals` and `view` stand as that section asks.
Both documents were validated over one stage table, and each stage built again says of itself what the standing one says.

Such a profile's stages keep what they hold, and a decision under way and a new one run the same stage objects.
A profile that changed, and a new one, start empty, and read the count of sends that the profiles kept beside them read.

A label writes no signal.
Into the view it writes only headers the view does not list yet.
A `manual` label adds its key's headers.
Under the sticky override a label of a policy the override places adds the override's headers, beside a main policy whose binding lists none (`consistent_hashing`).

Section 5.1 keeps every profile across a view that differs in its header list alone.
So a label that comes or goes resets no stage of another model's profile, wherever its headers stand in the list.

A `cache_aware` label writes its model's own entry of the document's `index` block, where it differs from what the document answers for that model without it.
The block size and the cache boundaries stay one for the document, and a label that names another one is refused.

The engine reads one entry and keeps one record of sent prefixes for a model, whichever of its phases read one: a single request decided inside a lent placement map reads none (section 4.5).
Classic keeps a tree for each policy object.
The gateway lends a tree for a single request's model and one for each side of its pair, each sized by the model's one entry.
So where one model id is served by labelled regular workers and by a pair at once, the pair's side of that model reads the label's entry.
It reads the entry's kind, the size of its tree, and its bound of the engine's record.

That holds where the document is built from the routing settings.
Where the operator supplies a document, and on a controller, the document decides, and no label is read.
In a gateway a registration whose label does not name what places its model is answered with a warning, under either kind of document.

### 3.4 A validated document

Validation turns a `PolicySpec` into an `AppliedSpec`.
An `AppliedSpec` holds the built profiles and bindings with their stage objects.
It also holds what is resolved once from the document: the block size, the hash depth, each binding's routing-key sources and the signals.

What a policy remembers lives in several places, among them:

| What | Where |
|---|---|
| what a stage remembers | its stage object, inside the `AppliedSpec`. It belongs to one generation of the document, or to several where a document put in force on the same engine object keeps an unchanged profile's stages (section 5.1) |
| what belongs to one worker list (round robin's counter) | the engine's value for that list (section 5.2) |
| the record of sent prefixes | the engine object (section 5.1) |
| a sessions rule's pins | the engine object: one table for the engine's life |

`DocumentManager` (`document/operator/document_manager.rs`) applies, lists and rolls back generations.
It can keep the last eight generations in a folder, one file each, and roll back to one of them.

A gateway reads the supplied file by the crate's one read of a document (`Format::read`), the read an apply and a controller's file pass.
A file whose name has the extension `json`, in any letter case, is read as JSON, any other name as YAML (`Format::of`); a file named only `.json` has no extension and is read as YAML.
Either form is read into values first, and the document is built from those values by one typed read.

So a YAML document reads as JSON does.
Text that looks like a number, a boolean or a null is written in quotes.
A key with nothing under it is refused where a list or a map must stand.
A list item with nothing in it is refused in a list of the spec's own.

A key with nothing under it reads as a key left out where the field may be null.
A binding's `profile`, `plan`, `overload`, `routing_key`, `sessions`, `shadow`, `canary` and `admission` may be.

A local tag, as `!mine`, is refused by its name on a value, a list, a map and a key.
A global tag is read as YAML reads it.
On a scalar `!!int`, `!!float`, `!!bool` and `!!null` type it, or refuse it where its text is none.
Any other global tag reads a scalar as its text.
A global tag on a list, a map or a key changes nothing.

These rules are the reader's, `Format::read`.
A program that reads the spec's type with a YAML library of its own gets that library's reading, and none of the reader's bounds.

A number reads one way in both forms and in every build: a whole number of 64 bits as itself, and any other as the nearest double.
The crate's manifest asks the JSON library for its exact reading (`float_roundtrip`).
A field of single precision takes the number by a cast, so one that rounds past the largest single reads as infinite there and the spec's check refuses it by its field.

A key written twice is refused by name in both forms.
Three numbers read apart, by the forms' own rules: a zero written `-0`, a number past a double, and a YAML whole number in hex, octal or binary.
A field that the typed read refuses is named by its path.
A document that does not read into values is refused in the words of its form's reader, with a line and column where the reader has them.
A document past 128 KiB (`MAX_DOCUMENT_BYTES`) is refused by its size, unread.

### 3.5 The stage interfaces

A filter, a scorer and a picker are three traits (`engine/framework.rs`).
Each has two required methods, shown here.
The others have default bodies, and all but one are not shown: most are switches and short paths that the built-in stages use.

```rust
pub trait Filter {
    fn name(&self) -> &'static str;
    // keep or drop one worker for this request
    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool;
}

pub trait Scorer: Lifecycle {
    fn name(&self) -> &'static str;
    // write one score for each surviving worker
    fn score(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], kept: &[u32],
             out: &mut [f32]) -> TieBand;
    // a gate of the scorer's own weighs load against cache affinity
    fn balances_load_against_affinity(&self) -> bool { false }
}

pub trait Picker: Lifecycle {
    fn name(&self) -> &'static str;
    // order up to four targets
    fn pick(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], kept: &[u32],
            scores: &[f32], band: TieBand, out: &mut Targets);
}

// What a stage may hear about the requests it helped place. All optional.
pub trait Lifecycle {
    // on_decision_issued, on_dispatched, on_completed, on_released, on_membership, on_signal
    // hears: which of the first four the engine tells the stage. By default all four where
    // needs_lifecycle is true, and none otherwise. The engine reads the answer when it is built
}
```

The built-in stages:

| Kind | Names |
|---|---|
| filter | `healthy`, `not-overloaded`, `has-capacity`, `has-room`, `not-tried` |
| scorer | `least-load`, `least-requests`, `fewest-sessions`, `session-affinity`, `prefix-affinity`, `kv-pressure`, `warmup-slice`, `bucket`, `consistent-hash`, `resident-work`, `least-cost` |
| picker | `best`, `round-robin`, `random`, `power-of-two`, `count-first`, `power-of-two-count-first`, `passthrough`, `manual`, `best-with-temperature` |

`best-with-temperature` draws its targets by score under a temperature, from the request's seed.
A row weighs `exp((score - best) / (spread * temperature))`, where the spread is the best combined score less the lowest, and each alternate is drawn the same way among the rows left.
At a temperature of zero it picks as `best` does.
Beside a `prefix-affinity` stage it still draws over every row, one that holds none of the prefix among them: the draw among the holders is that stage's own `temperature` (section 3.3).

A program that embeds the crate can add stages of its own under new names (`StageRegistry::filter`, `scorer`, `picker`) and validate documents against that table.
The engine keeps the names it refuses under.
The registry takes a host's stage of such a name, and the check refuses a document that names it.
A stage answers the name it is registered under at every build, or the check refuses the document that names it.

The table can also carry the program's own judge of a document (`StageRegistry::judged_by`).
The check asks the judge first, at every door that validates over the table, and answers a refusal of the judge's as its own.
A judge builds no stage.

A table can say two things more of its program, and the check asks each behind the judge and ahead of the document's content.
One is what a caller of the program's requests can be (`StageRegistry::resolving_callers`): the check refuses a binding's tenant, a canary's tenant or a priority band that no request of the program has, in the program's own reason.
The other is that the program asks a single request at the `single` phase alone (`StageRegistry::asking_singles_at_the_single_phase`): the check refuses a shadow by one profile on a binding whose phase list leaves `single` out.
A table that says neither is asked nothing.

**[built]** One default method is shown, `balances_load_against_affinity`: a scorer of a program's own that weighs load against affinity must answer it, because a pair's lift rests on it.
A scorer that answers yes places a request by who holds the prompt's beginning, and a gate of its own bounds where it sends the request by the workers' load: `prefix-affinity` moves a request off that worker once it is loaded well past the others.
Under a binding that steers, a pair's prefill profile with such a scorer is decided with the overload filter lifted, so a prompt stays on the prefill that holds its beginning while that worker is over its thresholds.
The lift rests on that answer alone, as classic's rests on its policy's answer of the same name: `LoadBalancingPolicy::balances_load_against_affinity` (`model_gateway/src/policies/mod.rs`), read where `select_pair` places a pair (`model_gateway/src/routers/common/placement.rs`).
`prefix-affinity` and `warmup-slice` answer yes, by their spill gate.
What a stage reads says nothing of a gate: a stage that reads the cache records and answers no keeps the filter for its profile, a scorer a program adds answers for itself, and a plugin's stage answers no.
A filter or a picker has no such word: one that reads the cache records keeps the filter for its profile.

**[built]** Such a stage keeps building when the crate grows.
For each type below, the table says whether it is marked non-exhaustive and how code writes it:

| What | Types | Marked | How code writes it |
|---|---|---|---|
| the events a stage hears | `Signal`, `Membership`, `ReleaseReason`, `TransportClass`, `EventKind` | yes | a `match` on one keeps an arm for the rest, and a case with named fields is matched with `..` and made by its call |
| the answers a stage gives as an enum | `ScoreSpread`, `ScoreFront`, `DrawUnit` | yes | as the events are |
| the records a caller builds | `Needs`, `Outcome`, `Plain`, `TokenKey`, `TextKey`, `EncodeMember`, `PoolWord`, `Stated`, `PlacedPair` | yes | a stage writes its `Needs` as one chain from `Needs::NONE`, a call a flag. A host makes an `Outcome` by `Outcome::reported`. Each of the other seven is made by its call (`Plain::of`, `TokenKey::of`, `TextKey::of`, `EncodeMember::of`, `PoolWord::of`, `Stated::of_limit`, `PlacedPair::of`), which takes every field the record has today |
| what a host lends a request, and its start | `Request`, `PlaceRequest`, `Prompt`, `Demands`, `HashSeeds`, `LentList`, `PairLists`, `EncodeLists`, `WorkerData` | yes | a host starts each from its call (`Request::of`, `PlaceRequest::of`, `LentList::of`, `PairLists::of`, `EncodeLists::of`, `WorkerData::of`), from its constant (`Prompt::NONE`, `HashSeeds::PLAIN`) or from its `Default` (`Demands`), and assigns the fields it knows. No literal of one builds outside the crate, and a pattern on one ends with `..` |
| the records a stage answers with | `Shortlist`, `HeadRule` | yes | each is made by its call |
| the view a stage only reads | `RequestFacts`, `Candidate`, `Constraints`, `PoolFacts`, `LoadRow`, `AffinityFacts`, `AffinityRows`, `AffinityHolder`, `Health`, `MediaCounts`, `Header`, `ZoneCapacity`, and its enums `HashKind`, `SignalSource`, `OverloadRegime` | yes | code outside the crate starts a record from its `Default`, or a `Candidate` from `Candidate::ready`, and assigns the fields it knows. It never matches one whole, and a `match` on one of the enums keeps an arm for the rest |
| what a policy document states | `ProfileSpec`, `RoutingKeySpec`, `IndexSpec`, `BucketParams`, `CostMargin`, `Match`, `OverloadSpec`, `KeySourceSpec`, `BindingSpec`, `ResidentWorkParams`, `LeastCostParams`, `BestParams`, `BestWithTemperatureParams`, `HasRoomParams`, `Bounds`, `HeaderMatch`, `SessionsSpec`, `CanarySpec`, `SignalSpec` | yes | ten of them have no start (`ResidentWorkParams`, `LeastCostParams`, `BestParams`, `BestWithTemperatureParams`, `HasRoomParams`, `Bounds`, `HeaderMatch`, `SessionsSpec`, `CanarySpec`, `SignalSpec`): code outside the crate builds none: it deserializes one, or takes one in a spec the crate made, and a start comes the day a caller needs one. It starts seven from their `Default` and assigns the fields it knows (`IndexSpec`, `BucketParams`, `CostMargin`, `Match`, `OverloadSpec`, `KeySourceSpec`, `BindingSpec`). It makes a profile by `ProfileSpec::of` and a routing key by `RoutingKeySpec::of`, each from the one field a document must write. A pattern on one ends with `..`. The doc of the module `document` says this once for the nineteen a document states: the own doc of such a record is its description in the published schema |
| the parts of a decision, of a lease and of a profile | `Target`, `Pair`, `Trace`, `Shed`, `Queue`, `LiftedVeto`, `DemandFacts`, `Lease`, `LeaseKind`, `Dispatch`, `WeightedScorer`, `Profile`, `Binding`, `PairPools`, `EncoderFacts`, `EncodePool`, `EncodeItems` | yes | code outside the crate starts a record from its `Default` or from its call (`Target::of`, `Pair::of`, `PairPools::of`, `WeightedScorer::of`, `Profile::of`, `Binding::of`) and assigns the fields it knows. A `Trace`, a `Shed` and a `Queue` are answers: a caller reads one and builds none. It never matches one whole, and a `match` on `LiftedVeto` or `LeaseKind` keeps an arm for the rest |
| what a host states of a worker, of a store's history and of a signal | `EncodeOffer`, `PairingDescriptor`, `Position`, `SignalCell` | yes | code outside the crate starts an offer, a descriptor or a position from its `Default` and assigns the fields it knows. It makes a cell by `SignalCell::of`, which takes both of its fields, or starts from `SignalCell::NONE`. A pattern on one ends with `..` |
| what a host starts a service or a plugin with | `Config`, `Listener`, `ElectionConfig`, `ElectionSettings`, `WorkerFollowerSettings`, `PemFile`, `ClientIdentity`, `Exposure`, `BreakerSpec`, `Abi`, the three records named `Tls`, and the elector's `LeaseRecord` | yes | code outside the crate starts an exposure, a breaker, an election's configuration, its timing or the elector's lease record from its `Default` and assigns the fields it knows. It makes each of the others by its call. `Config::of` takes the three fields a host must state. Each other call takes every field the record has: none has a neutral value, and a TLS left out by silence would be a plaintext listener or a plain dial. A pattern on one ends with `..` |
| the wire's messages, enums and oneofs, under the `protocol` feature | every generated message, enum and oneof of `service::proto`. Its clients and servers carry no mark: each holds a private field | yes, by one row of the build script | code outside the crate starts a message from its `Default` and assigns the fields it knows. A pattern on one ends with `..`, and a `match` on a wire enum or oneof keeps an arm for the rest |
| what no caller builds or matches whole | `Pick`, `Overlap`, `HeldDecision`, `HeldDecode`, `SessionRule`, and every other public enum or record that no program outside the crate builds or matches whole | yes | a caller reads one by its fields, and starts one from its `Default` or its call where it has one. A `match` on one keeps an arm for the rest, and a pattern on one ends with `..` |
| what a caller builds or matches whole | a store's checkpoint | not yet | each takes its mark with a call to start from, and its module or its own declaration says so |
| the enums closed by design | `Decision`, `Decided`, `ShedReason`, `Side`, `Phase`, `Role`, `Said`, `Pairing`, `Head`, the elector's `TickOutcome`, and the client's `Answer` | no | a caller answers every case of them, and a new case must stop its build |
| the records closed by their shape | a record of one value: `WorkerId`, `LeaseId`, `GatewayId`, `TieBand`. A record with no field, as the stage `Best` | no | its one value, or its name, is the whole record |
| the records closed by their own doc | `DispatchCounts`, a lease as a store holds it: `LeaseRecord`, `DecodeSide`, `Sides`, and a gateway's routing settings: `RoutingSettings`, `RoutingKeyOverrideSettings` | no | a further number goes on `CreditedDispatches`. A store's door takes a lease's record or its decode side whole, and a store answers both parts: a field that joins stops each writer's build until the writer states it. A gateway's literal of the routing settings with no rest stops its build at a setting that joins, until the gateway states it |
| an enum with no case | `DiscoverySettings` in a build without discovery | no | it has no value, and a caller may match it with no arm |

The crate's lint lines hold the table.
`clippy::exhaustive_enums` and `clippy::exhaustive_structs` are on at the crate's root.
A public enum, or a public record whose fields are all public, fails them unless it carries the mark or says why it does not: at its declaration where it stays closed, and where it waits for its call at its module's head or at its own declaration.
The store's modules that leave the crate, and its index of cache events, take no mark: each says why at its head.
A module that says so at its head quiets its lint for every type in it, so a mark inside such a module is held by review until the module's last waiting type is marked.
No lint reads a case's own named fields: beyond the events above, such a case carries no mark yet.

## 4. The data the engine reads

Rule 2 says the engine keeps no copy of worker data.
This section says where the data lives: in structures of the worker crate and of the kv-index crate.
The Grand Central crate adds structures of its own, among them the engine's hash table (section 4.5) and the controller's value for a worker list and its holder (section 4.1).

### 4.1 The worker registry **[built]** (`smg-worker`)

The registry holds every worker object and publishes, for each model, the list of its workers.

```rust
// crates/worker/src/registry.rs (the fields that matter here)
pub struct WorkerRegistry<G> {
    workers: Arc<DashMap<WorkerId, Arc<dyn Worker>>>, // every worker, by id
    model_index: ModelIndex<G>,                       // model id -> the published value of that model
    event_tx: broadcast::Sender<WorkerEvent>,         // Registered, Removed, Replaced, StatusChanged
    // ...
}

// The value the registry builds each time a model's list changes.
pub trait Generation: std::fmt::Debug + Send + Sync + 'static {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self; // build the value for this list
    fn members(&self) -> &Arc<[Arc<dyn Worker>]>;   // the list it was built for
}
```

`G` is the host's own type.
Whenever a worker joins, leaves or is replaced, the registry builds a new list and a new `G` for each model the worker serves, and for each model it leaves, and readers get the new value whole.
A published list is never changed.

The gateway's `G` holds the model's workers and its lists by role and protocol (prefill workers over gRPC, regular workers over HTTP, and so on).
The controller's `G` holds its lists by role alone, with the workers of every protocol in one list.

The controller's holder lends each role's list with its cell and with what its rows state of each worker (`Objects::lent`).

Beside a pair's two lists it hands their pair classes (`Objects::pair_classes`): each worker's class by its place in the list as lent, under the store's own pairing rule over what the rows state.
On a wire that carries one runtime's request, a pair with a worker whose runtime is unknown goes behind every other pair: the rule states a prefill's partners in those other pairs as its first partners.
So a controller makes a pair on one known runtime ahead of a pair with such a worker, as a gateway does on that wire (section 9.2).
The classes hold a model's workers of both wires in one table, so a pair of the HTTP wire is a first pair too: no order stands between the wires, and a frame decided over both has no twin in a gateway's own placement, which places each request on one wire.

A row whose facts change gets a new worker object, so the registry builds a new list and a new `G` for each model the worker serves, and for each model it leaves.
The classes are derived once for a `G` and a pairing mode, at the first ask, and stand with it.

A controller knows no admission window of a gateway.
So it reads a pair's admission open (`OpenAdmission`), as the rows its store builds state it.
The gateway that asks gates capacity when it commits: the HTTP pair router and the gRPC pair stage each place the answer under their own prefill admission's read (section 11).
The gRPC encode stage places an encode request's answer so too.
The crate's call for a pair reads that admission where it places the answer: of the target's two places (`Asked::place`).
A host that queues a pair at an admission of its own reads the controller's refusal first (`Asked::refused`) and places it at once: a pair its controller refused takes no place in that queue.

All of it stands in a build with the `worker-host` and `in-process` features, as a controller's is.
A controller's decision of a pair, at its prefill and at its decode call, reads it (section 10.1).

Beside its encoder list and its prefill list the holder hands the two columns an encode request's decision reads (`Objects::encode_columns`).
They are what the encode side reads of each encoder and the encode class each prefill names, by a worker's place in the list as lent.
The classes are the engine's encode rule (`EncodeClasses::derive`) over what the rows state.
The columns stand in the same build.
A controller's decision of an encode request that carries its items reads them (section 10.1).

### 4.2 The worker object **[built]** (`smg-worker`)

```rust
// crates/worker/src/identity/basic.rs (shortened)
pub struct BasicWorker {
    pub metadata: WorkerMetadata,                 // the worker as configured: URL, models, role, protocol
    pub runtime: ArcSwap<WorkerRuntime>,          // its changing state
    pub circuit_breaker: ArcSwap<CircuitBreaker>, // closed, open or half-open
    // connections and clients
}

// crates/worker/src/runtime.rs (the fields a decision reads)
pub struct WorkerRuntime {
    status: AtomicU8,                              // Pending, Ready, NotReady, Failed, Draining
    load_counter: AtomicUsize,                     // requests in flight on this worker
    worker_routing_key_load: WorkerRoutingKeyLoad, // requests in flight for each routing key
    overloaded: AtomicBool,                        // the overload flag
    stall: AtomicU8,                               // the liveness flag and its reason
    // health-check counters, prefill admission, warm-up marks ...
}
```

Who writes it: the health checker (status), the load monitor (overload, liveness), the request's load guard (the in-flight counters), request outcomes (the circuit breaker).
A controller serves no request: the leases its store holds on file write the in-flight counter there (`HostCount`), and a gateway's report of such a lease's completion writes the circuit breaker (section 11).

A pool's overload regime (`OverloadRegime`) counts the overload flags that stand over the workers a decision may take before the overload veto: the veto refuses none of them, some, or every one.
A controller's leader tells it for each model and zone on `WatchRegime`, read off the worker objects as a decision reads them.
The stock controller hands a decision no regime.

These are the main writers, not all of them.
The status is also written at a drain, at a registration's activation, by the registry itself where a worker leaves or comes from a peer's record, and, on a host that follows a controller, by its worker host, which lays each status it is told.
A controller's standby is told by its leader's log.
A gateway's watcher (`service/watcher.rs`) is told by its watch of the controller's workers: a gateway under a controller's address runs it (section 11).
The liveness flag is also written on the word of the stream a worker pushes on (section 4.3), of a passed probe and of a request's own token stream.

A decision reads a worker's routing state in one read: `Worker::routing_state()` gives ready, circuit breaker, stalled, overloaded, the in-flight count and the count of requests processed.

### 4.3 The load reports **[built]** (`smg-worker`)

```rust
// crates/worker/src/load/state.rs
pub struct LoadSnapshot {
    entries: HashMap<Arc<str>, LoadEntry>, // worker URL -> its last load report and when it was taken
    kept: FxHashMap<Arc<str>, LoadEntry>,  // worker URL -> the last report of one whose load call fails
}
pub type LoadReceiver = watch::Receiver<Arc<LoadSnapshot>>; // how a reader follows new snapshots
```

The load monitor polls each worker (every 10 seconds by the gateway's default) and takes the load records that workers push.
A worker whose pushed records are fresh is not polled.
A new snapshot is published after each poll, and for pushed records at most once in 20 ms.
A snapshot is never changed after it is published.
Where a worker's load call fails, the next snapshot holds no entry of it, and its last report is kept beside the entries, for `LoadSnapshot::report_or_kept` alone: where it states a running or waiting request, and no further than the first poll that finds its sample 30 seconds old (decision 12).

**Who opens the stream.**
A worker pushes on a stream that its host opens to it.
The worker crate's collector connects to the worker and subscribes, and the worker answers on that stream (`crates/worker/src/kv_events/`).
It sends its cache events with the load records that ride them, or its load records alone, as its host asks.

A gateway asks a worker for its cache events where what places the worker reads them.
Otherwise it asks for the load records alone, and opens no stream where its load monitor wants no loads of the worker.

A controller asks a worker for its cache events where the worker's registration asks for them, or, for a worker its own discovery found, where the document in force reads cache events for the worker's first model: its record states that at the find, and again behind each document applied later.
Otherwise it asks for the load records alone, on every replica: its load monitor wants the loads of every worker the replica dials.
It asks for an engine's cache events on one stream: a data-parallel engine's rank 0 streams every rank's events.
For each rank above 0 it opens a stream of load records alone, and takes that rank's records from it.

The collector hands the load records to the load monitor and the cache events to the index of cache events (section 4.5).
Only a worker dialed over gRPC has such a stream; the monitor polls the others.
A worker dials nobody for this, so it needs no address of a gateway or of a controller.

The host that opens the stream is the process that holds the workers' data (the table of section 1): the gateway in classic and with the engine in the gateway, the controller with the engine in a controller (section 10.2).
So a worker's data takes one way in every mode.
Only the process that opens the stream changes.
A controller's collector hands its load monitor the load records while the replica leads, and a standby drops them (section 10.2).

### 4.4 The in-flight counters **[built]** (`smg-worker`)

A route creates one `WorkerLoadGuard` for the worker it chose.
The guard adds one to the worker's in-flight counter, and to its routing key's counter.
It lives as long as the request is on that worker.
At its drop it takes one off and tells the worker's `RequestCompletionSink` that a request ended.
Every path passes through it: success, error and a client that went away.

### 4.5 The cache records

A cache-aware policy sends a prompt to a worker that already holds its beginning.
Three records can name that worker.

| Record | What it holds | Written by | Lives in |
|---|---|---|---|
| A. the index of cache events | for each block of tokens, which workers hold it | the workers' own cache events | `kv-index`: `ChainIndex`, wrapped by the gateway's `KvIndex`; one for each model |
| B. the token tree | the token prefixes this process sent to each worker | the policy, at each decision | `kv-index`: `TokenTree`, one for each model in the `ModelTrees` of each policy object |
| C. the string tree | the same for text prompts | the policy, at each decision | `kv-index`: `StringTree`, one for each model in the same `ModelTrees` |

A prefill-decode setup has a classic policy object for each side, so each side keeps its own trees.

Classic reads exactly one record for a request:

| The request | The model | Record |
|---|---|---|
| has token ids | has an index of cache events that holds at least one block | A |
| has token ids | has no index, or its index is empty | B |
| has no token ids (text) | any | C |

This is classic under its default, `--cache-index tree`.
Under `--cache-index hash` classic reads none of the three: it keeps a table of placements with a time to live for requests with token ids, and balances a text request by load.

A host may lend the engine that table (`CacheIndexes::placement_map`).
The engine asks for it at the single phase alone, and the gateway lends it there.
A single request is then decided inside the table's read and write, as classic decides it.
As a rule the deepest boundary with a live holder that the decision's pass keeps names the holders, of three addresses at most.
A holder that soft filters alone refuse is still named where no other worker passes every filter: the pass lets a soft filter step aside there, and says itself which rows stay.
The stock filters hold one soft filter, the one of the workers a retry tried.
So under them a retry that has tried every worker is still named its holder.
Classic's retry reads its map among them all too, unless KV pressure sheds the read.
The worker the request goes to is written at every boundary the prompt reaches.
There the engine reads no record of its own and no cache events.

So under a host that lends the table, the table serves the single phase and the engine's record every other phase, and neither reads what the other holds.
A prompt sent at the single phase and again alone at another, over the same workers, can then go to another worker.
Under a host that lends no table, the phases that read a record of the model read one.
The gateway asks for a request over one list by the one call (`InProcess::place`) alone, which states the single phase for it, so the gateway meets no such prompt.

The table's read and write are classic's own two functions (`live_holders_in`, `record_in`).
What still differs from classic lies in what the engine asks around them.
A route's own rule on a worker is asked behind the pick, where classic narrows its workers by it ahead of its read: a deepest head whose one kept holder the rule refuses is not passed for the next, and the request goes to the first of the pick's targets the rule admits, where there is one.
A document of an operator's own can list two soft filters, a room rule beside the retry's.
The holder test does not run the pass, so it has a limit there.
Where no worker passes both filters, the pass can drop the named holder, and the request is decided with nobody named, where an exact reading would try the next head.
A request the overload fallback steers is written for its worker, where classic's fallback writes none.
The table is the one of the model the request names, where classic takes its first healthy worker's first model: the two part for a model that workers of different first models serve.
A head of more than 16,777,216 tokens is priced in single precision, where classic's double holds every count.
And as under a tree index, a pool of more than twice the preset's sample, 32 workers, can be decided over a draw of 16 rows and the rows the table names, where classic scans every worker: a request no holder keeps can then go to another worker.

A head names a row for each worker of the list at a holder's address, and more rows than the pick's sample are drawn among.
The routing settings sample 16 where a head holds three addresses, and the gateway's registry keeps one worker an address.
So a document of an operator's own with a smaller sample, or a host that lists more workers at one address, may draw a holder out untested.
In such a document a `prefix-affinity` threshold above zero also follows a head by its share of the request, which classic's hash decision does not read: the routing settings write zero.

Under either, the routing settings translate to a `prefix-affinity` threshold of zero and a `warmup-slice` that names nobody.

Where a host lends no table, and at every phase but the single one, for a side of a pair as for a request asked alone there, the engine follows classic by its record of sent prefixes: under an index of the kind `hash` the record is keyed at `view.boundaries` alone.
So a request of token ids can go back to the worker its head at a boundary was sent to.
A request that carries fewer block hashes than its first boundary has whole blocks, or one hashed by its text, is recorded nowhere.
Neither is a request of token ids that holds no whole block: classic's map keys no prompt shorter than its first boundary.
Several things differ from classic there.
The engine keeps no time to live: as a rule a placement stays until the record's size bound takes it.
As a rule it keeps every worker sent a head as its holder, where classic keeps three.
A key ends at the last whole block under its boundary and keys every request that holds those blocks, where classic asks for the boundary's every token.
A head is priced by those blocks, where classic prices the boundary's tokens.
A boundary under one block, or of more whole blocks than `view.max_block_hashes`, keys nothing, where classic keys every boundary the prompt reaches.
The record names a request the deepest head it holds for a worker of the list it is read for, ready or not: where the decision refuses that head's every holder, the head is not passed for a shallower one, as classic passes it.
And where the model's index of cache events holds a block, the engine reads record A for a request of token ids, which classic under `hash` does not read.
The routing settings never raise `view.max_block_hashes`, so a gateway whose settings state a boundary past those blocks says so at its start in one warning that names the setting, `cache_boundaries`; a supplied document states its own view and gets none.

Both trees are read and written in one walk: the walk finds the longest stored prefix, hands the match to the policy, and stores the request for the worker the policy chose.
So no write is lost when many requests decide at once.
A tree is brought back under a size bound (67,108,864 for a model by default, summed over the workers: the tokens each worker holds, or for text the characters of the nodes each worker stands on plus 1024 for each such node) by an eviction pass every 120 seconds.
Between two passes it grows past the bound.

A request's prompt is stored under its **cache partition** (cache salt, extra value, adapter), so that two tenants' prompts never match.
The gateway derives the partition once for each request.

The rest of this section describes the engine under an index of the kind `tree`.
Under `hash` it asks its host for no tree.
A request decided inside a lent table reads no record, so none of the record's faults below reaches it.
Where the record stands under `hash`, it keys a request as said above: one given as text has no key there.
Its second fault below stands there too.
So does a rule of its third: on a request of token ids, a profile a scorer of which reads the index's holders neither reads nor writes the record for a worker the index holds a block for.

**The engine today [built].**
It reads record A through two small traits that the host implements over its own index (`CacheIndexes`, `CacheIndex`, in `engine/in_process/overlap.rs`).
For what it sent itself it keeps a record of its own: a hash table behind one lock for each model (`tracking/prefix_predictor.rs`), not a tree.
That record has three faults, each seen on a cluster (section 13.3):

1. It holds at most the first 256 blocks of a prompt (4,096 tokens by default).
   A match needs a 0.3 share of the prompt, so past 13,653 tokens a prompt stops matching.

2. Its write waits for no lock.
   On the cluster a write that met the lock held was lost, so writes were lost when many requests arrived at once.
   The deciding thread now keeps what such a write has left and writes it on behind a later pick of its own.
   Until that stands no other thread reads it, and a thread keeps eight: what newer ones push out is lost.

3. Under a tree index a decision that reads a column can read and write it: each side of a pair, and a single decision whose profile is named no row.
   A decision that is named its rows asks it for no worker there, below: a single request, and a side's phase asked alone.
   Under a hash index a decision that is named its rows can read and write it too, where its profile reads sent prefixes and no lent table decides it, by the next paragraph's rules.

   Where a decision reads the record, these rules say for which worker.
   For a request that has token ids, a profile a scorer of which reads the index's holders neither reads nor writes it for a worker the index holds a block for.
   A profile that reads the record alone (`source: predictor`) can read and write it for any worker of its list.
   A request given as text asks no index: a decision that reads a column under a tree index can read and write the record for any worker, and a hash index keys no text.

   One limit follows: a profile that reads the record alone knows its own sends to a worker with a block, and none that a profile reading cache events placed there over the same pool.
   A pair's decode side and a decode request asked alone can be two such profiles.
   Classic keeps one policy for a model and one for each side of a pair, so it has no twin for this limit.
   A single request with token ids that the index names alone, below, asks the record for no worker at all: that is classic's rule and no fault.

   So under a tree index a side's column holds what its own side sent, and nothing of a request of its phase that was asked alone and named its rows.
   One that was handed its column whole can write the model's record as the side can, and the side's column can read it.

   Under either kind of index the record keys nothing of a request of token ids that holds no whole block.
   Such a request is named nobody and written for nobody.
   Classic's tree stores a prompt's whole pages and none of a prompt under one page, and its accounting keys a prompt's whole blocks.
   Under a hash index it shows where the first boundary is one block: classic's placement map keys no prompt shorter than its first boundary.
   A block is counted by the size that hashed the prompt.
   On a served controller that is the size the frame states, whatever size the controller itself holds of the model.

   A second limit stands on a pair's side that its host lends no tree, as a served controller's is.
   The record keys a prompt by the blocks its gateway hashed.
   A gateway hashes by the size its workers registered, and by the configured page where they registered none.
   Classic's tree reads the configured page alone, so the two answers part where the two sizes differ.
   Under a registered size of 16 and a page of 64, a prompt of 48 tokens sent again stays on its pair here and goes by load in classic.
   Under 64 and 16 it is the reverse.

One more limit is in its reading of record A: it asks the index by at most the first 256 blocks of a prompt, where classic asks by every block.
Two conversations alike in their first 4,096 tokens then tie.
A local probe showed it (18 of 32 next turns kept, where classic kept every one); the cluster run did not.

**The engine as designed [partly].**
It follows classic's rule above: one request reads one record.
For B and C the engine keeps no tree of its own.
The host lends its own trees, through the trait it already answers for cache events (`CacheIndexes`).
A host can keep them in the crate's owner of lent trees (`LentTrees`), which the host makes and holds.
The engine decides inside the lent tree's one walk, as classic does, and the walk stores the request once, for the worker the request goes to.

- **[built]** A single request that hands token ids, for a model with no index of cache events, under a profile that reads sent prefixes and names the holders' rows, as the `cache_aware` preset does: the host lends its token tree (`CacheIndexes::token_tree`) and hands the request's entry already named under its cache partition (`RequestMaker::token_key`), so the naming stays written once, in the host.
  The engine calls the tree's walk alone.
  The tree's size bound and a worker that left stay the host's to keep.

- **[built]** Under a tree index a request that is named its rows, and whose host lends no tree for it or names no entry, is named its holders by nothing but the index of cache events.
  Where the index names none, such a request is named no holder (the rule below).
  Under a hash index no tree is asked for.
  A request whose host lends no placement map for it can be named by the hash table there (above), and one that a lent placement map decides is named nobody where it names no entry.

- **[built]** A request placed by the one call (`InProcess::place`) hands its entry too.
  Its caller states the entry with the prompt (`Prompt::entry`), and the call's own maker asks it where a decision reads the tree.

- **[built]** The tree is written for the worker the request goes to.
  The tree's walk asks the request's maker which target of the pick its caller sends to (`RequestMaker::sends_to`), best first, and stores the prompt for the first one: for no worker where the caller sends to none.
  The one call answers by the read it makes of a target itself: ready, and admitted by the route's rule.
  So a call that decides again stores the prompt once, for the worker it sends to, and a call shed under the rule's name stores nothing.
  A maker that does not answer is stored for the pick's first target.
  A pick that a session's pin made ahead of the walk stores nothing where the engine's record of sent prefixes was told to forget a worker, or told the workers that stand, in between: its worker may be gone.

- **[built]** The one call takes a target by the answer the tree's walk was given on it: a worker's state is read, and its route's rule asked, once a decision.
  So the tree names the worker the prompt went to.
  A worker that stops being ready behind that read is still sent to, as under classic, which also stores its selection ahead of the send.
  The hash table is written by the same answer, where a decision writes it: for the first target its caller sends to, and for none where it sends to none.

- **[built]** A request given as text can be decided the same way in the string tree its host lends, where the host names the request's entry by its text (`RequestMaker::text_key`).
  The tree is asked for whatever the model's index holds: an index speaks of token blocks.
  The gateway lends its string trees, and names a request's entry there by classic's own key.

- **[built]** A decision inside a lent tree reads the match by its own two numbers: its size and the request's, in the tree's unit, tokens or UTF-8 bytes, a partition's marker in neither.
  A host whose ids are no token ids states how many tokens one page of its tree stands for (`TokenKey::page_tokens`), and the engine counts both numbers by it.
  The built-in prefix stage divides them as classic does, with nothing rounded to a block.
  Where the share is over the stage's threshold every worker of the match is a holder, though the match is under one block.
  The held prefix's price counts the match's whole blocks, as classic's does.
  A pick of any worker the match named states the two numbers, whatever the share, and names the tree as where they came from.
  A holder's row still counts the request's whole blocks, a text's windows in bytes: a host's own stage or a plugin's reads those.

- **[built]** Where no lent tree decides a single request that is named its rows under a tree index, the index of cache events names its holders, or nobody does.
  Which is by the stages of its profile and by the request:

  - the request hands token ids, its model's index holds a block, and its profile is not the next item's: the index, as on classic's road of cache events.
    A worker the index holds no block for is named by nothing.
    So where the index holds blocks for some of a model's workers alone, no holder is named among the others;

  - every other request is named no holder.
    One is a request under a profile that reads its holders in a tree alone.
    A scorer of such a profile reads sent prefixes (`source: predictor`), and no scorer, filter or picker of it reads the index's holders.
    The engine names such a profile no warming row.
    So a warm-up stage of it says nothing of a single request: it sends no miss to a warming worker and diverts no hit.
    A picker that draws its rows takes in no warming row beside its draw either.
    A tree's rows carry no block of the index's, which that stage tells a miss by, and classic slices its misses on its road of cache events alone.
    One is a request with token ids under a model whose index holds no block.
    One is a request given as text, which asks no index.

  For a profile that reads its holders in a tree alone the engine asks for the token tree beside an index too.
  So under a profile that reads sent prefixes, a host that lends its trees and names the entry of each request that hands a prompt meets none of the three: the gateway does.
  With no tree lent, a single request whose rows the engine names under a tree index is named its holders by the index, or by nothing.

  Beside an index that holds a block no other profile is lent a token tree.
  So a prefix stage that reads sent prefixes alone, beside another stage that reads the index's holders, is told none for a request of token ids there.
  A request given as text, whose host names its entry, can be decided in the lent string tree all the same, and that stage is then told its match.

  Under a hash index the hash table can name a single request too, where no lent placement map decides it: for the workers the index holds no block for, and for none where the index names it alone.
  Where the request's profile reads the hash table alone, the table's holders are named ahead of the index's.

  The engine reads an index that holds no block as no index.
  The gateway hands the engine a model's index whenever the model has one, and the index says whether it holds a block (`CacheIndex::holds_a_block`).
  A decision asks that word where it takes its list's table, and a word that moved reads the table again.
  So a model's first block, and its last block's leaving, decide the next request.
  Classic asks its index ahead of its trees too, for a request of token ids under a tree index that it does not shed for KV pressure first.

  While one decision reads the table again, the others decide by the table that stands.
  So the old word decides for the length of one read.
  A host of its own may hand no index while its index holds no block (`CacheIndexes::index`) and keep the word's default.
  The engine then learns of a first block, and of a last block's leaving, with the list's next table, up to a second later.

  Two more things are left under a tree index, each at a model's start.
  A list whose table was read before its host had the model's index was handed none, and learns of the index with its next table.
  A table read between the chain index's link of a model's first block and its count for that worker reads the worker as holding none.
  The index then names nobody for that worker until the table's next read, as for any worker's first block under an index that already holds one.
  Counting ahead of the link, in the index's own crate, ends it.
- **[partly]** Under a tree index the hash table left every decision that is named its rows: a single request, and a request of a side's phase asked alone.
  It is neither read nor written there.
  A host of its own that asks a side's phase alone is named by its index or by the tree it lends for that phase, else by nobody.

  The hash table has left a side of a pair that walks the token tree its host lends, two items below, and no other side of a pair.
  Nor has it left a single decision whose profile is named no row and is handed its column whole: a tree's match fills the column of a pair's side alone.
  Under a hash index it left a single request that is decided inside a placement map its host lends (above).
  Another decision can still read it there: where the host lends no map, at a phase other than the single one, or for a profile that is handed its column whole.
- **[built]** A prefill-decode pair decided over worker lists reads the host's index of cache events and the hash table for each side, by the side's own list: the index, where the request has token ids, for the workers it holds a block for, and the hash table for the others.
  A request given as text reads the hash table for every worker of each side's list.
  So does a side whose own profile reads the hash table alone, whichever profile a request of its phase asked alone resolves to.
  Behind its pick it writes the first target its caller sends to into the hash table, a side at a time, where the index does not speak for that side's worker: it speaks for none on a request given as text, and for none to a side whose profile reads the hash table alone.
  An encode request's first decision does the same for its pair.
  It writes neither side where its caller cannot send to an encoder the decision placed (`RequestMaker::sends_to_encoder`).
  Classic keeps trees for each side.

- **[built]** The engine reads a token tree a side.
  A side of a pair whose own profile reads the hash table is decided inside the token tree its host lends for the side's phase, for a request with token ids whose host names its entry (`RequestMaker::token_key`), where the model's index holds no block.
  The side's match fills its column, in whole blocks, and the same walk stores the request for the side's worker of the first target its caller sends to.
  The hash table is neither read nor written for that side.
  The sides answer apart: one can walk its tree while the other reads the hash table.
  The entry is asked for once a decision, by the page of the first side that holds a tree: of two trees of two pages the prefills' is walked, and the decode side reads the hash table.
  The decode asked again walks the decodes' tree alone, and an encode request's pair walks as a pair does.
  A host lends a side its tree from the start.
  Where a list's table was read with none lent, the decision that reads the first table lent one still reads the hash table.
  The one call (`InProcess::place`) hashes no block of a pair's prompt where both of its lists hold such a tree: a side that walks reads no hash, and a side that walks no tree after all has them hashed for its read of the hash table. **[planned]** A side's string tree, for a request given as text: such a request reads the hash table on both sides.

A decision of the engine publishes no insert to other gateways.

**What the workers send and what they do not.**
Only record A comes from the workers: the cache events they push fill the index and nothing else.
Records B and C are the deciding process's own account of the prompts it sent, written by its policy at each decision.
No worker pushes them and no worker's stream carries them.
In classic the gateway's policy keeps them.
With the engine in the gateway the gateway keeps them, in the crate's owner of lent trees, and lends them to the engine.
On main it lends both trees to a single request, and a token tree of its own to each side of a pair, under a document that reads the prefixes sent to each worker (section 9.2).
A single request with token ids is decided inside its token tree, by classic's own key.
That holds where its model has no index of cache events, or one that holds no block, and its profile reads sent prefixes and names the holders' rows.
A request the gateway holds as text alone is decided inside its string tree, by classic's own key, under such a profile and whatever the model's index holds.
Under a tree index a single request with token ids of a model whose index holds a block reads the index alone, where the table its decision takes read the index as holding one and a prefix stage of its profile reads cache events.
Where that stage writes an accounting time (`accounting_ttl_ms`), such a request reads the engine's record of sent prefixes beside the index, and its pick is written there: a placement names its worker for that many milliseconds after its last send, as the classic policy's booked dispatch does beside its index of cache events.
A hash index reads no such time, as the classic policy's hash index books none.
Under a profile that reads its holders in a tree alone it can be decided inside its token tree beside that index.
Under a tree index a single request that is named its rows is named no holder where no tree decides it and the index does not name it.
Under a hash index the gateway lends the model's placement map in the trees' place.
Under a profile that reads sent prefixes and names the holders' rows, a single request with token ids is decided inside it whatever the model's index holds, and the engine asks for no index there.
A gateway lends each side of a prefill-decode pair a token tree of the side's own: one of the prompts sent to the model's prefills, one of those sent to its decodes.
The engine asks for a side's tree under a tree index, where the side's profile reads sent prefixes and the model's index holds no block.
A pair's request with token ids is then decided inside the trees, a side at a time (the built item above).
An encode request's pair is decided the same way.
A gateway lends a pair no string tree and no placement map.
So each side of a pair reads the hash table for a request given as text, and for every request under a hash index.
Where the model's index holds a block, a side reads the index and the hash table by the side's own list, worker by worker: on a request with token ids the index speaks for each worker it holds a block for, and the hash table for every other, or for every worker under a side's profile that reads the hash table alone.

**A controller keeps a tree of its own [built].**
Its worker host keeps one token tree a model (`SentTrees`) and lends the model's tree to its engine for a single request.
No token id crosses the contract (section 11), so the tree is keyed by block hashes.
A frame of token blocks names its entry by the block hashes it carries, as deep as the decision reads them.
Each block stands as its hash.
The tree's page is two ids, the hash's two halves, and a block is one page, whatever its size.
So a match is whole hashes, and the request's key states the block's size as the tokens one page stands for (`TokenKey::page_tokens`).
The engine counts each page of the match as that many tokens: it reads the match as a count of tokens, as it reads a gateway's tree, and asks for the tree by the rules above.
So under a tree index a served single request of token blocks can be decided inside the tree, where the model's index holds no block and its profile reads sent prefixes and names the holders' rows, as the preset does.
A pair's side is lent no tree: the controller's engine can read its hash table there, and the index of cache events that its worker host keeps (section 10.1).
Under a hash index no tree is asked for, and the hash table can name a single request's holders.
One page leads an entry: the request's cache partition, as the two halves of its seed.
A frame's block hashes leave a partition's extra key out, so that page parts two partitions that carry the same hashes, and the engine takes it off a match's length.
A frame hashed by windows of text names its entry the same way, a page a window.
Its key states the tokens one window stands for: the window's bytes over four.
Its leading page is the partition's seed with every bit turned, so the two kinds share no entry in the one tree.
The engine states such a request's match in bytes again, and it ends where a window ends.

The controller keeps the tree as a host must.
It holds each model's tree to that model's `index` entry: `max_size`, in tokens summed over the workers, met every `sweep_s` seconds.
A page counts there as one block of the spec's size: the tree is held to `max_size` divided by that size, in pages, and to one page at least.
The hash table is held by the same rule under a tree index, over the block size its model's workers registered where they registered one.
Between two passes a tree grows past it, and at the longest `sweep_s` no pass starts: that tree is held to no size, as a gateway's is.
It takes a worker that left out of every tree, by the worker's address.
Both run on the tick of its presence sweep, on a thread that may block: no decision runs either.
A spec that changes a model's `index` entry changes what the tree that stands is held to from its next pass on, and nothing leaves at the apply.
A replica that stops leading keeps its trees, and one that leads again reads what it wrote before.

What it does not do.
A prompt is matched by its hashed head alone, 256 blocks by default: two prompts alike that far tie.
A frame can state a block so long that its blocks' tokens together pass 4,294,967,295: its match and its size are each read as that most.
A frame that states another block size than the spec's is counted at the spec's by the size's pass.
A frame of text whose window is no whole number of four bytes names no entry, and is named no holder.
A served text request's match is whole windows in bytes, where a gateway's string tree counts exact UTF-8 bytes.
Beside an index of cache events that holds a block the tree is not asked for, so a frame of text is named no holder there.
A frame that names its worker writes no entry.
An entry is written at the decision, for the answer's first target: an answer that does not leave has written it, and a gateway that sends to a later target leaves the tree naming the first.
A replica's trees are its own: one that takes the lead holds nothing of what the leader before it sent.
A worker's entries leave at the pass behind its leave, so a next life that took its address ahead of that pass loses what it was sent by then.
A frame that holds no whole block names no entry: it carries one hash and states fewer tokens than one block, as the hash table keys nothing of it under a tree index.
The tree's limit is the hash table's on a pair's side: an entry holds the blocks its gateway hashed, at the size its workers registered, where classic's tree reads the configured page.
So the two answers part where those sizes differ.

One change was made outside the Grand Central crate first **[built]**: classic's trees moved out of its policy object into one store type of the kv-index crate (`ModelTrees`), with no behaviour change.
Classic's policy object keeps its trees in that type.
The gateway keeps the trees it lends the engine in the same type **[built]**.

### 4.6 Who writes and who reads

| Structure | Written by | Read by classic | Read by the engine |
|---|---|---|---|
| a model's worker list | the registry, at each membership change | yes | yes, the same list |
| the worker object's state | health checker, load monitor, load guard (on a controller, the leases on file), outcomes | yes | yes, at each decision, and once more for each worker of a target the placement call tests behind the pick; the rows of a pair's decision and of an encode request's are filled with no read of it where every worker of their lists has published that it is available and no stage reads a count; every other decision over a list whose workers have all published so writes its rows ready too, and reads each count of the worker's own state; the follow of a key's settled pin on the short path reads its worker's object |
| `LoadSnapshot` | the load monitor | `least_load`, `cache_aware`, `power_of_two` | yes, the latest snapshot; a controller's deciding thread gives it with each request, where the document keeps no report |
| the index of cache events | the workers' event streams | `cache_aware` | yes, through `CacheIndex`; a controller lends its engine the index in its worker host's KV tables (`worker_host/kv_read.rs`) |
| the two trees | the deciding policy: classic's, or the engine inside the tree's walk | `cache_aware` | the host's own trees, lent: the token tree **[built]**, the string tree **[built]** |

## 5. The engine

The engine is in `engine/`.

### 5.1 The engine object **[built]**

A gateway has one engine object.
It is built once, from the policy document in force at its start, and holds the document's stages and what they remember.
It holds no worker of its own: the registry that its host hands it (section 8.1) holds them.
A later document is put in force on the same object (`InProcess::apply`).
The engine holds its document as one value and replaces it whole, and a decision reads one document from its entry to its end.

A controller keeps one engine object too, built at its store's start.
The store puts each document it applies in force on it, by `InProcess::apply`, the call of a host that keeps one engine (section 8.1, step 6, and section 10.2).

The session table stands across the call.
So does the record of sent prompts, as a rule: a document that keys a model's record another way can start that record anew, by another kind of the model's index or by other boundaries under a hash index (section 4.5).
So do the stages of a profile whose name and text did not change, with what they remember, under the rules that follow.
No stage is kept unless both documents were validated over one stage table: the stock one, or one table of the host's own that took no stage between the two validations.

A profile's stages are built from its own block, the document's `view`, its `signals` and the `plugins` entry of each plugin the profile names.
So a new document that changes `view` or `signals` builds every profile anew, with one exception.
The exception is a view that differs in its header list alone (`AppliedSpec::keep_from`).
A view that differs in any other field builds every profile anew.

A changed `plugins` entry builds anew the profiles that name its plugin, and no other.
A plugin hears a lease's words through one stage: its first `score` or `pick` place, with the profiles taken in name order.
Where an apply builds that stage anew, the new stage of the plugin's name takes over its hearing: the plugin hears a lease issued before the apply to its end.
A kept profile that names the plugin elsewhere forwards none.

The exception is safe because no stage is built from the header list.
A validation's own stages read four values of the view: the block size, the boundaries, the bound of block hashes and the age limit of load reports (`check_profile`, `document/spec/validate/profile.rs`).
A stage of the host's own is built by a factory that is handed no header list.
Of the view it is handed the age limit of load reports alone (`StageBuild::load_report_reader`, `stages/registry.rs`).
The keep's own premise holds here too: a factory builds from what it is handed.

A stage that reads a request's header reads it by its place in the list of the document its decision runs under.
A plugin's stage reads the places its host's exposure names, and a stage of the host's own reads the places its code names.
So a kept stage and one built anew read the same header under any list.
A binding names its headers by name, and every binding is built new.

A profile is built anew too where one of its stages, built again, says otherwise of itself than the standing one.
That is other words of a request's life to hear, or anything else the engine reads of a stage when it builds a profile.
The words to hear and `Lifecycle::keeps_loads` are compared as the two stages answer at the apply, and as each answered at its own build.
A factory of the host's own may build such a stage.
A stage built again under another name is no such stage: the check refuses its document.

A count of sends stands where the standing document holds one under the same settings, whether a profile that reads it is kept or not.
A profile built new reads that count, and a send is counted once, whichever of the two engines is told it.
A count under settings that no standing count has is built new, and takes a copy of the sends the standing counts hold (`Engine::succeed`).
One count is the exception, where both documents state an admission's load limit: a load limit's count under another report delay.
Under no time limit it goes on with a standing count, one under no time limit that counts each send whole.
That is the count its load limit read, where the push leaves it behind or a count that no load limit reads keeps its settings, else one left behind.
It reads that count's entries by its own delay (`Engine::keep_from`).
Where a count that no load limit reads keeps those settings, that count is built new and takes a copy.
Where a second load limit's count holds the count its load limit read, the load limit's count takes a copy of it and is told each later word (`DispatchCredit::copy_told`).
Each profile that reads it is built anew, though its name and text did not change.
The count that an admission's load limit of `sent.uncached_tokens` reads is no such count: it credits a send's remainder.
Under settings that no standing count has it is built new and takes a copy.
Under no time limit its load limit reads that copy as ended.
Under a time limit the load limit reads each send of the copy to that limit, at the size the copied count gave it: whole, where that count counts whole.
Profiles whose stages read a count under the same `sent_ttl_ms` and `sent_report_delay_ms` read one count.
A document that states neither, as the one built from the routing settings does, puts them all under one.

A word of a lease issued under an earlier document is told by one rule, in a gateway's own process and on a controller: the stages kept since the lease's document hear it where they name it (`Lifecycle::hears`), every count of sends in force takes a dispatch, the session table hears it, and a stage built since hears nothing.
A pair's decode was counted where its side was issued, by the counts then in force, and its dispatch enters none (section 6).
Either host keeps one session table for its engine's life, so a lease's word reaches the table its claim was made in.
On a controller the document in force at a word is the one its store's standing world holds, and a lease of a generation above it tells no stage (section 10.2).

One part of a stage built since hears on.
A stage that forwards a lease's words to something that outlives it, as a plugin's scorer or picker does to its plugin, names the part that forwards (`Lifecycle::lasting_part`).
Where a later document lets that stage's profile go, the stage of the same name in a profile built anew, where it names a part too, takes over its hearing: the engine tells that part, and not the stage's fallback, the later words of a lease the earlier stage could hear.
Stages are matched by name, one for one in the profiles' order, over one stage table that took no stage between the two documents: over a table that took one, nothing is carried.
A document that names the plugin under no `score` or `pick` ends its hearing of the leases in flight, and a later document that names it again does not take them up: a plugin that counts by lease bounds the life of each count.

A request's entry of the engine (a decision, a lease's word, a borrowed read of the document) reads the document through a reference its own thread keeps.
So do two reads that no request makes: the shadow counts a host reads at a scrape (`InProcess::shadow_counts`) and a kept decision a host reads for its explain answer (`InProcess::explained`).
The entries that are handed their document are one exception.
A controller's deciding thread calls such entries under its world's document (section 10.2), among them `decide_without_lease`, `decide_decode_without_lease`, `decide_encode_without_lease` and `count_shadow`.
An entry that is handed its document keeps nothing for its thread.

`InProcess::spec`, which answers a handle of the document in force, keeps nothing for its thread either.
Nor does the telling of a change of membership: each reads the engine's cell.
The engine's own task reads that cell for its load reports, and asks a list's value through the thread's reference, as a request's entry does.

The engine holds the number of the document in force in one atomic word, written behind the document at an apply.
A thread keeps one counted reference of the document it read last, and an entry compares that document's number with the engine's.

Where the two numbers are one, the entry takes a plain count on the thread's reference: no atomic exchange, and nothing allocated.
Otherwise it reads the engine's cell and the thread keeps what it read: at a thread's first entry, at its first entry behind a new document, and at each entry of a thread that asks two engines by turns.
On a thread that is ending and has let its reference go, an entry reads the cell each time and the thread keeps nothing.

So a replaced document lives until its last decision ends, its last handle is let go, and each thread that read it last asks an engine again or ends: at most one replaced document for each thread.

The stages that the document in force did not keep are dropped on the thread that lets the last reference go.
As a rule that is at the thread's next entry of an engine (a decision, a lease's word or a borrowed read of the document), or at its end.
A drop that panics there unwinds out of the entry.
The process aborts where the entry is made while the thread already unwinds, as a request's guard dropped with a report owed speaks for its lease, and at a thread's end.

```rust
// engine/in_process.rs
pub struct InProcess {
    document: ArcSwap<InForce>, // the validated document (profiles, bindings, stage objects and their state), its
                          // number, what is read of it once (which lease events it takes) and its
                          // shadow counts
    applied: AtomicU64,   // the number of the document in force: an entry compares it with the number of
                          // the document its thread read last
    clock: DecisionClock, // one clock for every decision and every load report's age
    leases: OwnWord,      // the last lease id reserved, by a pair or in a thread's run: one atomic counter,
                          // which starts at the bit of a gateway's own ids (bit 63)
    sessions: Arc<SessionTable>, // the pins of every key a sessions rule placed: one table for the
                          // engine's life
    affinity: Affinity,   // cache affinity: the host's index of cache events, and the engine's own
                          // record of the prefixes it sent, one for each model
    epochs: AtomicU64,    // how many list values were made
    held: HeldFaults,     // the panics the engine held, three counts: decisions that panicked, lease events
                          // and membership changes that panicked inside a stage, and steps of the engine's
                          // own task that panicked (the upkeep, the registry's follow, a telling of load
                          // reports). A controller's store reads them of its one engine
    loads: task::Loads,   // the host's load channel, once handed, and the newest load snapshot
                          // the engine's own task keeps at hand
    members: membership::Handed, // the host's worker registry, once handed: the engine's own task
                          // follows its events
    lists: HandedLists,   // the host's worker lists, once handed: the engine's own task fills their
                          // cells ahead of their requests
}
```

It compiles under the crate feature `in-process`.

### 5.2 The engine's value for one worker list **[built]**

For each list the registry publishes, the engine keeps one value.
It keeps the value in a cell that the host lends:

- The host keeps an empty cell beside each list it publishes (`ListCell`).
  It lends the list and its cell together with each request (`LentList`).
  The last point names the one list a host lends with another cell.

- The engine makes its value into the cell at the list's first ask, and reads it there from then on.
  Where the host handed the engine its lists (section 8.2), the engine's own task asks first.
  Otherwise the first decision over the list does.

- When the membership changes, the registry publishes a new list with an empty cell.
  The old value is dropped with the old list.

- A cell holds one value for each document its list was asked under, and a read passes each value made before its own.

- In a build that follows a controller, a cell also holds the places of its list's workers by the address of their objects, for a list of more than 21 workers.
  A host under a controller makes them at the first answer it places over the list, and finds an answer's workers by them.
  The cell is four words in such a build and two in every other.

- A host that puts a document in force while its lists stand publishes them again behind it.
  The gateway does so behind each document a worker's label puts in force (section 3.3).

- Such a host lends a list it never publishes again with a cell of the call's own, in place of the kept one.
  The value made for the call falls with it.
  The gateway lends its registry's list of no workers so: that list is built once.
  A cell of the call's own makes the places of a list of more than 21 workers at every call that places a controller's answer.
  That is one map made a request, where a walk stood.
  A host that asks a controller keeps its cell with its list.

An engine that kept no value for a list with no member would spare a host the last point's rule.
That stands open.

A host may know a fact of its workers that their objects do not hold.
It lends such a fact with the list (`LentList::facts`): one value for each worker, in the list's order.
The engine writes it into the worker's record (section 5.3) where it fills the cell.
Three such facts stand today:

- whether a worker takes images;

- the id the host knows the worker by, where the host keeps ids of its own: one for every worker of its lists or for none, and no id twice in a list.
  A debug build checks each list on its own where it fills the cell;

- what the worker states for a request's hard demands, which stands in a column beside the records.

`PublishedList` is a list, its cell and its facts as one value, and lends the three together.
A host builds one with the list at hand.
One built with facts reads its workers there.
So a host whose registry makes a generation's value under its own guard builds it behind the guard, at the list's first lending, in a once-cell of that value, and a lending reads that one cell.
The controller's holder keeps each role's list so.

The fill makes the list's records.

```rust
// engine/in_process.rs
pub(crate) struct PoolMembers {
    workers: Arc<[Arc<dyn Worker>]>, // the host's own list of worker objects, shared, not copied
    rotation: OwnWord,               // round robin's counter for this list
    records: OnceLock<PoolRecords>,  // the unchanging half of each worker's record (5.3)
    signal: OnceLock<(Box<str>, Phase, bool)>, // whether a decision over this list reads a named signal
    wires: OnceLock<WireModes>,      // which protocols (HTTP, gRPC, ZMQ) the list's workers speak
    alone: OnceLock<(Box<str>, Option<(AloneProfile, AloneAsks)>)>, // the profile one pick can
                                     // decide, or whose decision reads no built request, beside
                                     // what the short path asks ahead of it (5.6)
    shadow: OnceLock<(Box<str>, Option<ShadowWord>)>,  // the shadow of this list's model, where the
                                     // document names one
    affinity: PoolAffinity,          // this list's lookup table for cache affinity
}
```

The list of workers in it never changes.
The counter is one atomic word.
The cached values are built once or replaced whole.

### 5.3 One worker as a decision sees it **[built]**

A filter, a scorer or a picker never touches a worker object.
It reads one fixed-size record for each worker, 64-byte aligned, in a buffer that belongs to the deciding thread.

```rust
// engine/view.rs
pub struct Candidate {
    // identity: does not change while the list lives
    pub position: u32,       // the worker's place in the host's list; a decision names workers by it
    pub id: WorkerId,        // the id its host states, or a 64-bit fingerprint of the worker's address
    pub key: u32,            // stable identity used by hash-based placement
    pub role: Role,          // regular, prefill, decode or encode
    pub dp_rank: u16,        // data-parallel rank; a rank is a candidate of its own
    pub dp_size: u16,        // how many ranks its engine has
    pub wire_modes: WireModes, // protocols it serves
    pub engine_kind: u16,    // engine family, as a position in the document's list
    pub connector: u16,      // prefill-decode connector, as a number a host assigns; the document declares no list of them, and the crate's rows read 0
    pub pair_class: u32,     // which decodes a prefill can pair with
    pub zone: u16,           // zone, as a position in the document's list
    pub labels: u64,         // one bit for each label the document declares (at most 64)
    pub ec_compatible: bool, // usable for the encode side of an encode-prefill-decode request
    pub vision: bool,        // takes pixel media: an image or a video
    pub host_local: bool,    // reachable from one gateway only
    pub engine: u32,         // its engine's place among the list's engines; ranks share one

    // live: read again at every decision
    pub health: Health,      // healthy, breaker_open, stalled, draining, overloaded
    pub in_flight: u32,      // requests the host has on the worker now
    pub load: Option<LoadRow>,       // the worker's latest load report, if it sends any
    pub load_sampled_at_micros: u64, // when that report was taken
    pub session_hit: bool,   // the request's routing key is pinned to this worker
    pub session_in_flight: u16,      // requests of this routing key in flight here
    pub active_sessions: u16,        // routing keys with a request in flight here
    pub has_capacity: bool,  // the host admits one more prefill here
    pub has_room: bool,      // the host admits one more decode here
}
```

The identity half is filled once for a list and cached (`PoolRecords`, `engine/records/mod.rs`).
The live half is read from the worker object once for each decision.
A thread keeps the rows its decision of a single request wrote whole for a list.
Where its next such decision would copy from the same rows, and reads the same session counts, it writes the live half over them and copies nothing.
It keeps each list of a pair's decision and of an encode request's the same way.
Rows written ready stand as they are for the next decision that writes them ready, which reads no worker and copies no row.
A draw, the one held prefill of a decode decided again and a decode its host counts the request on leave no rows standing.
The load report comes from the load snapshot, a kept report included (decision 12), and is as old as its sample.
A snapshot's reports are converted once for a list and cached.
Until the list holds them, a record written alone takes its report by one read of the snapshot, which looks among the kept reports too where it holds no entry of the worker: a drawn worker's, a worker's that a routing key names, and the held prefill's of a decode decided again.

A pair's decision and an encode request's fill their records with no read of a worker object where every worker of their lists has published that it is available and nothing the decision runs reads a count: the records are written ready (`PoolRecords::stands`).
That word is the binding's own (`Engine::rows_stand_under`): the profiles of its pair's two sides and the shadow each names, its rule's placing assignment, and the encode side's profile too for a request that side lays its pass for.
Of the crate's own stages, the pickers `random`, `round-robin` and `passthrough` read none, and `manual` reads none under a rule that assigns at random.
The hash ring with no load bound reads none on a pair's side under the `best` picker.
Neither does `bucket` there: it leads a prefill by its own book of the tokens it booked, and of a record it reads the worker's id and its place.
The ring bounded by load reads one.
So does a ring's profile on an encode side: the encode pass holds a key to the encoders of a prepared input under a load bound of its own.
A `bucket` profile on an encode side is held to a read with it.
A scorer on a side the decision does not run, or under another binding, costs it no read.
A stage that reads a count of a session's requests holds every binding of its document.
The first decision behind a change of any published state asks each worker of its lists once, and a host's admission reads its workers as it did.

An encode request that states several items is read from the worker objects all the same where an encoder of its list hands a prepared input on.
The spread takes the encoders by their count of requests under every profile, and a record written ready states no count.

A decision whose records do not rest reads no worker object's routing state either, where every worker of the list has published that it is available: a single request's decision under any document, and a pair's or an encode request's that reads a count.
The list keeps the handle of each worker's own state from its making (`Worker::runtime_state`).
The record is written ready, and its count of requests in flight is one load of that state (`PoolRecords::counted`).
A list that holds a worker of a host's own type, or a worker under a published veto, is read object by object.
The decision reads the process's word of published states once, ahead of its records: a state published behind that read is read by the next decision.
A read of one record reads its own worker's object, as before, and asks no worker of the list.

The field `engine` numbers the list's data-parallel engines: records that state one number are ranks of one engine.
`InProcess` writes the numbers once for a list, where it finds the list's engines.
A default record leaves 0 on every record, which would read as one engine.
So the field tells engines apart only where the records' maker numbered them.
`InProcess` does, in process and in a controller.
A host that writes its own records numbers them itself, as the crate's example does (`crates/grand_central/examples/in_process/main.rs`).
The number holds within one generation of one list and is no id beyond it.

### 5.4 What a request states **[partly]**

```rust
pub struct Request<'a> {
    pub id: &'a [u8],                 // the request's id, as the host names it
    pub facts: RequestFacts<'a>,      // the request, as a policy may read it
    pub constraints: Constraints<'a>, // what only the deciding host knows
}

// engine/view.rs (31 fields in all)
pub struct RequestFacts<'a> {
    pub model: &'a str,            // the resolved model id
    pub phase: Phase,              // Single, Prefill, Decode or Encode
    pub tenant: Identity<'a>,      // the tenant
    pub priority: i32,             // priority band
    pub streaming: bool,
    pub max_output_tokens: u32,
    pub prompt_tokens: u32,        // the prompt's token ids, counted; 0 for a request of text alone
    pub prompt_chars: u32,         // the text's characters, counted where a stage reads a size
    pub prompt_bytes: u32,         // the text's bytes; `prompt_size()` is the tokens, else these over four
    pub block_hashes: &'a [u64],   // one hash for each whole block of the prompt, in order
    pub hash_kind: HashKind,       // the blocks are token blocks or text blocks
    pub block_size: u32,           // tokens (or bytes) in one block; 0 reads the view's
    pub namespace_seed: u64,       // the cache partition, as one seed
    pub session_key: Identity<'a>, // the routing key, derived as the binding says
    pub client_key: u64,           // fingerprint of the client's key, 0 if none
    pub attempt: u8,               // 0 for the first try
    pub tried: &'a [WorkerId],     // workers earlier attempts already used
    pub headers: &'a [Header<'a>], // the headers the document allows a policy to read
    pub media: MediaCounts,        // how many images, audio and video inputs; an image or a video asks vision
    pub seed: u64,                 // the only randomness a stage gets; kept in the trace
    pub budget_micros: u32,        // time left for the decision
    pub now_micros: u64,           // the host's clock at the decision
    pub ring: Option<&'a dyn LentRing>, // the hash ring the host keeps, lent to this decision
    pub ring_positions: &'a [u64], // where the request stands on that ring, as the host states it
    pub decode_ring_positions: Option<&'a [u64]>, // a pair's decode side's own places, where its two sides read the ring by two words
    // six more fields: `affinity`, the column the affinity stages read, and `named`, the rows named
    // in its place; `session_key_from_rid`, whether the request's own id gave the routing key; and
    // three that 5.8 speaks of: `signal_cells` and `session_counted`, which stay, and
    // `model_fingerprint`, which has yet to go
}

pub struct Constraints<'a> {
    pub excluded: &'a [WorkerId], // workers this host just failed to reach
    pub wire_modes: WireModes,    // the protocols this host can dial for the request
    pub overload_lifted: bool,    // the overload veto does not apply to this decision
    pub decode_later: bool,       // a pair's decode will be chosen after the prefill has run
    pub counted_on_decode: bool,  // the host counts the request on its first decode at a decode asked again
    pub subset_hint: Option<u32>, // decide over at most this many workers
    pub demands: Demands,         // what the request needs of its worker
    pub stalled: &'a [u32],       // positions the host itself holds back
    pub held: &'a [u32],          // those of `stalled` that no rule may lift
    pub places: Option<&'a [u32]>, // the places of the list the request may take; `None`: every place
    pub target_worker: Option<u32>, // the number a pair names its decode by, where the prefill is the decision's own pick
    pub(crate) counted: bool, // whether that number counts the places its decision's scratch keeps, where a binding's labels cut the side's places below them
}
```

What is not built in the engine: a request that states a subset hint is refused.
So is one that states protocols where a worker of its list, or of either list of a pair, is dialed over one it does not state.
The refusal names the input.
A controller's request states no protocols and no hint above zero: a frame's wires are stated as places of the list (section 10.2), and such a hint is dropped.

A pair's demand is kept a side at a time: each side of its two lists is held to the workers that meet it as that side's role is held to it, and a side it leaves nobody sheds the pair under that demand's stage, the prefills' first.

An encode request's demand is kept the same way for its pair, a side at a time (`EncodeLists::decide`), and by the encode pass for its encoders.
An encoder takes the media of a request that carries items.
So the encoders are held to the runtime, to vision and to the references, and each side of the pair as a pair's side is, less vision and the references (`Demands::beside_encoders`).
Beside the pair an encoder is held to no window and to no way of deciding a constraint (`Demands::beside_pair`): it runs neither the prompt nor the completion.
An encode request that stands alone has no pair beside it, and its one list is held to the whole demand.
A request with no item takes no encoder, and its pair's two lists are held as a pair's own.
A side the demand leaves nobody sheds the request under that demand's stage, the prefills' first.

One list alone is no pair.
A pair one of whose two lists holds no worker is shed with no endpoint under the stage `none`, ahead of its demand.
The door that lends the decision its lists makes that shed (`PairLists::decide`).
The shed names that list's side, the prefills' first.
The refusals a pair's decision makes before it reads a list stand ahead of that shed: among them the decline of a model with no pair plan bound (`binding`).

An encode request is shed the same way where its demand leaves one list nobody and the other list holds no worker.
With an item it says so behind its encoders' own answers.

No encoder is cut ahead of the encode pass.
The pass keeps the encoders' part of the demand in its one test of an encoder, a part at a time, against what each encoder states beside its record (`EncodePool::demands`): the runtime is the rest of the request's wire, the references and their pipeline stand with the items' references, and vision with the request's pixels.
An encoder that fails a part is no member of its class.
So what the encoders lack is named in the pass's own order, as classic names it, whether a request states a fact as a demand or as its own: an encoder that would take the request but for its images (`encode-vision`), a pushing encoder that takes the media (`ec-compatible`), the media (`encode-media`), the encoders (`encoders`).
No encoder is shed under a demand's own stage.

Three answers for the encoders stand ahead of a side's stage: a gap of their membership, encoders none of which is open, and a saturated fleet.
A host's places for the encoders stand beside a demand as beside none: the pass reads every encoder for what the model takes, and the places for what the request may reach.
The encoders' `places` answer waits behind a side's stage, as it waits behind a gap of the pair's membership.

A request with items that demands vision or a way of processing its references leaves that part of the demand to its encoders.
A decode asked again takes no items and would hold the decode to the whole demand, so the decode of such a request is not asked again: the entry declines one that states the later decode under `decode-later`, and a placement books its decode with its prefill.

A pair's encode items are decided over a host's three lists, with the pair's lease issued (`InProcess::decide_encode_at`).
The trait has no method for them: the one it had took no lists and could only refuse, and it was removed.

The encoders are the one list the engine narrows by protocol itself.
An encoder is named by its place in its list, and what its host says of it and of each prefill is laid by that place, so the host has no narrowed list to hand.
The decision leaves out each encoder that serves no protocol the request states, and a request with items is refused under `wires` where the list holds encoders and none serves one.
The pair's two lists are refused as a pair's are.

A request that states places of its list (`Constraints::places`) is refused too, and the refusal names `places`, where the request is a pair or an encode request: one list of places cannot hold a pair's two lists, or an encode request's three.
A single request that states places is decided among them.

A pair's host states each list's places beside its two lists (`PairLists::prefill_places`, `PairLists::decode_places`), and each side is decided among its own.
An encode request's host states its encoders' places as well (`EncodeLists::encoders_places`).
The encode pass decides its pair over the lists whole.
The workers it admits for the items are each side's places, among the places its host states: a place whose worker it left out opens none.
An item's encoder is one at the encoders' places, and a prefill that only other encoders hand to is not the pair's.

Where a list's places name workers and none of them takes the request, though a worker outside them does, the request is shed under `places`: it is held off every worker that takes it.
The places are its host's, or the ones its demand leaves.
No gap of the membership says that, and the gaps stay read over every worker.
A gap of the pairs' membership the encode pass reads (`ec-compatible`, `decode-vision`) is answered ahead of every list's `places`: no other place closes it.
What the pair's own decision answers stays behind the pass, under places as under none.
Places that name no worker of a list are no such case.
Such places of a side shed the request as they shed its pair alone, and such places of the encoders shed it as a list with no open encoder does.

A pair's host states its standing vetoes the same way, the places each list's vetoes mask and those a hold stands on (`PairLists::prefill_stalled`, `prefill_held`, `decode_stalled`, `decode_held`).
Each side reads its own, under an encode request too, and a pair's or an encode request's own mask is refused under the name `places`.
An encode request's host states the encoders' vetoes beside their list as well (`EncodeLists::encoders_stalled`, `encoders_held`), and the encode side reads them.

### 5.5 The decision **[built]**

```rust
// engine/decision.rs
pub enum Decision { Pick(Pick), Shed(Shed), Queue(Queue) }

pub struct Pick {
    pub targets: Targets,                // up to four targets, best first
    pub trace: Trace,                    // how the decision was made
    pub session_verdict: SessionVerdict, // what the decision did with the routing key
}
pub struct Target {
    pub position: u32,      // the worker's place in the list the host handed
    pub id: WorkerId,
    pub dp_rank: u16,
    pub pair: Option<Pair>, // the decode worker, when this target is a pair's prefill
}
pub struct Shed {           // the request is refused
    pub reason: ShedReason,
    pub emptied_by: &'static str, // the filter or picker that left no worker; two sheds of a
                                  // pair name it by the list they judged (section 8.2)
    pub retry_after_secs: u16,
    pub wait_allowed: bool,       // the host may hold the request (scale from zero)
    pub amount: Option<LimitAmount>, // the first amount with no room, under a limit's refusal
    pub side: Option<PairSide>,   // the side of a pair the refusal is for
    pub trace: Trace,
}
pub enum ShedReason {
    Saturated,      // the overload filter left no worker; for a pair over whole lists, the one
                    // list judged is wholly over its thresholds (section 8.2)
    FlowLimit,      // a queue is full, or a rate limit's budget is spent
    NoEndpoints,    // another filter left no worker, or the host handed no list
    PolicyDeclined, // the picker declined, no binding matches, or the request states what this
                    // engine does not honour
    Deadline,       // the decision's time budget ran out
}
pub struct Trace {
    pub profile: u16,                      // which profile decided
    pub survivors: Survivors,              // how many workers passed the filters, or none behind a draw
    pub top: [(WorkerId, f32); TRACE_TOP], // the best workers and their scores
    pub top_len: u8,                       // how many of `top` are set; a decision `place` keeps
                                           // for a single request or a pair sets none where no
                                           // stage takes its issue and the document keeps no
                                           // sample: no scan of the scores runs for them
    pub seed: u64,
    pub generation: u64,                   // which generation of the document
    pub lifted: LiftedVeto,                // a soft veto that was lifted for this pick
}
```

`Queue` (the request waits) is answered by the engine over worker lists under an admission in `enforce`, where its host holds requests ([the admission step](admission.md)).
No built-in stage issues one **[partly]**.

A pair's refusal names the side it is for (`Shed::side`): the role the gateway's own pair selection names in the same refusal, for which a host answers.
It is the prefill side where the prefill's picker declined, and where the prefills stand at their admission limit.
It is the decode side where the prefill was picked and the decode's own run refused.
A decode decided again names the decode side where its own run refused, and the prefill side where the held prefill left its list.
At a controller it names the prefill side too where the held prefill's row was written again since the pair's first decision, or the lease keeps no revision of it.

Where the prefill side places nobody else, the side is the first of these that holds, in that selection's order (`pair_pass` in `model_gateway/src/routers/common/placement.rs`):

1. a prefill list that holds no worker: the prefill side;

2. a decode list that holds no worker, and lists that both hold a worker where no prefill pairs with any decode (the index's refusal, `PairingRefusal` in `model_gateway/src/routers/common/pair_index.rs`): the decode side;

3. a prefill that pairs with a decode stands as it is, its admission limit aside: the decode side;

4. anything else: the prefill side.

That order is read over the lists the decision is handed.
One cut is made ahead of it.
Over lists that both hold a worker, a request whose hard demand no worker of a list meets is refused for that list's side, the prefills' first.
An encode request's pass makes no cut.
The workers it admits are each side's places and the lists stay whole, so the tests of a list whole read every worker of it.

Where both lists hold a worker and no prefill pairs with any decode, the demand's refusal parts from that selection, which asks the pairing first: section 8.2 names it open.
A demand's cut parts from it too where a pair stands only among the workers the demand left out: section 8.2 says how.

A pair whose named worker's number reaches nobody names the side it reaches nobody on, the prefills' first.
A named pair that cannot be sent to after all names the decode side where a pair of the call's last decision lost its decode alone.
It names the prefill side otherwise, as that selection asks the prefill first (section 8.2).

A pair held to its named prefill alone can be shed under `target-worker` behind a rule that takes no worker of a list.
It then names that list's side: the prefill side where the rule refuses the named prefill, whatever it would say of the decodes.
An encode request that names its prefill is answered so too (section 8.2).

A call's shed as saturated that stands behind a route's rule names the side of the list that selection judges among the rule's workers.
It is the prefill side where none of the rule's prefills can take the request, whichever list the decision said (section 8.2).
A shed made where no prefill of the lists pairs with a decode keeps its side under a route's rule: the rule is not asked behind it (section 8.2).

No side is named for:

- a single decision;

- a pair refused before either side was read: no binding takes it, or it states what a pair's decision does not honour;

- a call's shed with no endpoint that stands behind a route's rule, whose lists the rule narrowed, but for a pair held to its named prefill alone;

- a call's own refusals of no one list: under the route's rule's name, under the budget, and for what the call does not place;

- an answer that came over a link: the protocol's `Shed` has no field for it.

An encode request's refusal for a hard demand names a side as its pair's alone does.
Over lists that both hold a worker, that is the side the demand left nobody.
Where a list of its pair holds no worker, the request is refused for that list's side instead.
A refusal of its pair's own decision keeps that decision's side.
Its own pass names no side in its other refusals:

- ahead of either side's read: no binding takes the request, or it states a column or a named worker the pass does not honour;

- ahead of either side's read too: it holds an item, and its encode profile shows its rows to a plugin;

- for its encoders, and for an item;

- for the pairs its encoders serve, and for the decodes that take its images;

- for a list's places.

The HTTP status codes belong to the host.
The engine only says why.

### 5.6 One decision, step by step **[built]**

The host calls `InProcess::decide_at(maker, clock)`.
`maker` is the host's object for the request (section 8).
The call runs on the caller's thread.

The engine waits on no lock of its own, but for these.
Under a document that keeps a sample of its decisions (decision 7), a decision that is kept takes the one lock of the sample's ring for its push.
A decision that finds a list no lookup table for cache affinity (5.2) reads one, and a table stands for a second, or until the index of cache events hands a worker's number on to another worker or its word of holding a block moves, before one decision reads it anew.
Such a read takes the lock of the engine's map of the records of sent prefixes, once at most.
A stage that keeps state takes its own short lock (one shard of the session table or the record of sent prefixes, among them).
A decision that meets the one build of a list's value, or of a part of it, waits for it (5.2).

**The short path.**
A request is *plain* when it is a first attempt, names no tried or excluded worker and states no hint, no demand, no lifted overload veto, no later decode, no held-back worker and no places of its list.

A profile is decided by *one pick* when its picker needs nothing of the request, none of its scorers orders a single request's workers, it has no filter beyond the health tests, and its binding has no sessions rule and names no shadow and no canary.
A scorer says which phases' requests it orders (`Scorer::orders_at`).
Of the built-in scorers, `bucket` alone leaves a phase out: it orders a prefill's workers and no other request's.
On main four pickers pick so: round robin, `random`, `passthrough` and `best`.
So the `bucket` preset decides a single request by one pick.
A `least-cost` scorer with no send term and no signal term orders no single request's workers under round robin, `random` or `passthrough`, which read no score: the engine leaves it unasked there.

A binding that names an admission that is on is decided by none: wherever this section asks for no shadow and no canary, it asks for no such admission too.

A binding that lists labels is decided by none either, but for the pick that the one call for a request makes among the workers that carry them (section 3.1): wherever this section asks for no shadow and no canary, it asks for no label too.

A profile whose picker leaves the placement to its binding's sessions rule is decided by one pick too, for a request that states no key of the rule: where the rule's assignment is `random`, the profile holds no scorer and no filter beyond the health tests, and the binding names no shadow and no canary.
The pick is the `random` picker's draws (the table below): they come from the calling thread's sequence, where the assignment's draw on the full path reads the decision's seed.
Under any other assignment such a request takes the full path.

At such a place a request that states a key takes the short path too while its key's pin stands.
The place allows it where the rule holds no cap of a key's requests.
The one call for a request (`InProcess::place`) asks it where the document has it ask a key first (step 2): such a document keeps no sample, and nothing beside its session table takes a lease event.
The call derives the key ahead of the request's making and reads the key's pins.
It follows the first pin whose worker stands in the list and reads eligible, the worker the full path follows.
It follows only a *settled* key: one that holds a pin, on which no claim stands and none was withdrawn whose pin a send may yet put back.
A dispatch on a pin of such a key writes nothing in the table.
A key that is not settled costs that one read ahead of its making, and no clock read.
The key is renewed as the full path's follow renews it.
No request is built, no pick is written and no lease exists.
The placement names the key and owes its send all the same, as under a lease: the send tells the table the request's dispatch.
That word writes nothing while the key stands settled, and puts the worker back among the key's pins where a claim took the pin's place since the follow.
A key that is not settled, a pin that is not eligible, a request under any other document and a host's own maker take the full path, where the rule places the request under a lease.

A profile that one pick decides under no rule is decided by one pick under a sessions rule too, for a request that states no key of the rule, where its binding names no shadow and no canary.
The rule places no such request: it pins a key and counts a key's requests, and the full path runs the profile for a request with no key as under no rule.
The pick is the profile's own picker's (the table's first four rows).
Under round robin such a request and a new key's first request take the turns of one rotation, the list's own.
A request that states a key takes the full path, where the rule places it.

A profile whose one scorer is the hash ring keyed by a key's own text, under the picker `best`, is decided by one pick as well, for a request that states no key the ring places by: no routing key and no client's value.
The ring ranks no row for such a request, and on the full path `best` draws it a worker by the decision's seed.
The profile holds no filter beyond the health tests, and its binding states no sessions rule and names no shadow and no canary.
The pick is the same draws (the table's last row).
A request that states either value takes the full path, where the ring places it.
So does every request under the prefix form of the ring, under a bounded-load rule, beside a second scorer and under another picker.

1. The engine asks `maker.plain()`.
   The request takes the short path where all of this holds:

   - the request is plain and a single one;

   - the host handed one list;

   - every worker of the list is dialed over a protocol the request states (where it states any);

   - the list's model is bound to a profile that one pick decides, or to a profile that one pick decides for a request with no key, and the maker says the request states none.
     The engine asks the maker there alone, with the document; a maker that does not say reads as one whose request may state a key.
     At a ring's place it asks two words: whether the request states a routing key and, behind a request that states none, whether it states a client's value.

   The picker, or at such a place the rule's assignment, then names a worker by its own rule, and the engine answers with its position.

   | Picker | Its rule |
   |---|---|
   | round robin | It adds one to the list's counter and takes the worker it lands on if that worker is eligible. Where it is not, the engine reads the list once and the rotation picks among the eligible workers. |
   | `random` | It draws a position below the list's size from the calling thread's own draw sequence, and again while the worker drawn is not eligible, eight draws at most. Past them the engine reads the list once and draws among the eligible workers. |
   | `passthrough` | It takes the first eligible worker in the list's order. |
   | `best` | With no scorer that orders the workers, every worker ties. It draws among them as `random` does, by the same rule. |
   | the `manual` picker under a rule of assignment `random`, and `best` behind the hash ring keyed by a key's own text | For a request with no key, the `random` picker's draws: a position below the list's size from the calling thread's own draw sequence, and again while the worker drawn is not eligible, eight draws at most. Past them the request takes the full path, which draws among the eligible workers: the two together are a uniform draw over them. The list is not read behind the draws. |

   Where no worker of the list is eligible, the request takes the full path.
   Where the engine's one read of the list found no eligible worker, the list remembers it under the process's count of published worker states.
   While that count stands, about the next 255 picks that would read the list do not, and the full path behind each reads it once.
   Picks that run at the same moment may take one of the 255 between them, so it can serve more.
   A turn that round robin took of the list's counter is handed back first.
   Where the full path then draws the list's turn, the request takes one turn of its list.
   Where it draws none, the request takes none: a later attempt, and a request the full path declines ahead of its draw.

   Between the two writes another request can take the next turn, and the draw then lands on that turn too.
   Where a worker turns eligible in that moment, both requests can go to that one worker, and one turn of the list is passed over.

   Classic takes one turn too where its pass finds nobody over a whole list that holds a worker.
   Over a list that a wire or a route's rule narrowed it steps no list.
   A retry's list is whole where no untried worker is available and neither a wire nor a rule narrowed it: classic steps it once there, and the engine's retry takes no turn.
   Where a worker came free behind that pass it takes a second step of its list, and the engine's request takes the turn handed back.

   A request can state a route's rule (section 8.2).
   Under a picker that takes turns the rule of a request that names no worker is asked of every worker of the list ahead of the pick.

   Where it refuses a worker and takes another, the pick is made among the workers it takes.
   Each of them is read once, and those that are eligible take turns by a rotation of their own, in strict order.
   The request takes no turn of the whole list, as under classic.
   The rule is asked of the pick all the same, and where it refuses the pick the call decides again among the workers it took.

   Over a list every worker of which publishes its state available, none of them is read for the pick of a rule that takes a third of the list's workers or more.
   The set of the workers the rule takes is named by the list's own records, and the pick is that set's turn: the same rotation, stepped once.
   A list with a worker that publishes a veto or no state keeps the read of each.

   A rule of that share asks the list whether it rests: one load where no published state moved, and one question of every worker behind a state that did.
   From that share on the question costs a request less than the reads it saves.
   A rule that takes fewer asks the list nothing and reads its own workers, as before.
   It takes no answer another decision left either: the look costs every such request, and it pays only where an answer stands.

   It is still one pick, and step 2 holds for it.
   Where none of the workers it takes is eligible, the request takes the full path among them.
   So do a retry and a request that states a demand.
   So does every such request under a host's own picker that takes turns: the pick among a rule's workers is the built-in `round-robin`'s alone.

   Where the rule refuses no worker, the request takes the road a request with no rule takes, and the list's turn.
   The rule is asked of its pick all the same.
   Under a picker that keeps no order the rule is asked of the worker picked.
   Where it refuses that worker, the call decides again among the workers the rule takes.
   Under the crate's own `passthrough`, which picks in the list's order, the call decides no second time there: the rule is asked on of the list in that order, from the worker behind the pick, and the first eligible worker it takes is the request's place.
   A document that keeps a sample of its decisions or takes a word on a lease, a host's own picker and a call that holds places already keep the second decision.

   A pair and an encode request take the full path, and they are held to their rule's workers the same way where a picker that may decide a side of the pair takes turns.
   The rule is asked of every prefill and then of every decode ahead of the first decision.
   A list of which it refuses a worker and takes another is decided among the workers it takes, and a list of which it refuses none takes the turn a request with no rule takes.
   Where it takes no worker of a list, or no prefill that pairs with a decode, the first decision is made over the lists whole.
   A side of that decision takes no turn of its list where every profile that may decide the side runs under the crate's own `round-robin`.

   A host whose rule answers of a worker's construction alone can lend a cell beside it (`RuleCell`, `PlaceRequest::admits_kept`): one cell a rule, for the two lists of one generation.
   The first request asks, and the cell keeps the places the rule takes.
   A later request is held to them and asks the rule of neither list ahead.
   Where they leave no prefill that pairs with a decode, or no decode, it is decided as the first was, over the lists whole.
   The rule is asked of each pick's two workers all the same, so a rule that turns under its cell sends no request to a worker it refuses.
   It costs the evenness of its turns, and a placement where it takes no kept place: that request is shed.
   A build with debug assertions asks both lists again and panics there.

   The picker's word is read by the request's model alone, ahead of the request's facts.
   For a pair and an encode request it is read of every pair binding the model's requests can take, and of each one's canary: the call is held where any of those pickers takes turns.
   A request that is then decided under pickers that keep no order is decided among its rule's workers all the same.
   A single request of a model whose first binding states a fact of the request (section 3.1) has no one profile, so its rule is asked of its decision's targets under any picker.
   A turn the rule refuses there goes to the next target (section 14).
2. If no stage of the document needs lease events, that is all.
   No request is built, no clock is read, no lease exists, and the host owes the engine nothing more.
   Where the session table alone takes them, that is all too: the table is told nothing of such a pick, whose binding states no sessions rule or whose request states no key.
   A settled key's pin followed on the short path builds no request and holds no lease either: the clock is read once, for the key's renewal, and the placement owes the table its send (the short path, above).
   Under both the worker is handed with no second read of it.

   The one call for a request (`InProcess::place`) asks that pick ahead of its own maker, so that nothing of the request is gathered for it.
   It does so where one pick decides every single place of the document, no binding names a target source, no stage, count of sends or session table takes a lease's events and no sample is kept.
   A place whose admission states a limit of tokens is answered no pick there: its request is built, and takes its whole decision.
   Where the session table alone takes a lease's events, no sample is kept and one pick decides every single place for a request that states no key, the call asks first whether its request states one, by the sources its binding names.
   A request that states none is picked there.
   One that states a key follows its key's settled pin there, where the rule's assignment decides its place's request with no key and the rule holds no cap (the short path, above).
   Any other one that states a key is made with the key that word derived, and its rule decides it: no source is read twice.
   Where the counts of sends, with an admission's load limits, are all that take a lease's events and no sample is kept, the call asks that pick ahead of its maker too, and the placement owes its send (section 6).
   It does so where one pick decides a single place for every request and the request of every other single place is built.
   So no single place asks a key or is decided with no request built, and no binding matches by a fact of the request.
   A request of another place has no pick by its list's word, and is asked its decision behind that word.
   Under any other document the call reads a named target, asks a draw of two (step 3) or asks a decision first, and that decision asks the pick, as every other entry's does.
   A request that names its profile (`InProcess::place_overriding`) is asked what the document that decides it asks.

   A document a binding of which asks a fact of the request in its `match` is asked that pick too, where one pick decides every single place but for its match.
   A match by the estimated uncached tokens is the exception: each request of such a document is built (section 3.1).
   The document's `view` lists no header, and no binding names a source of a routing value: the placement of a request that is built names the request's key, and a pick's names none.
   The call asks the list's word first, as under any document that asks a pick: a model one binding takes whole is picked by it.
   Behind a word that names no pick, the call states what a match reads of a plain request with no request built (step 3), and the binding those facts find names the profile that picks.
   Each request is placed by its picker's own rule, as its decision placed it: the rotation's turn of the list's own word, the first worker of the list that passes, or a uniform draw among those that pass.
   A request no binding takes, and one whose pick keeps nobody, is asked a decision behind the pick.

   Under a document that keeps a sample (decision 7) the engine asks the maker the request's id behind the pick, and reads the clock for a place it keeps.
   A maker that answers the id itself builds no request for it, as the maker inside `InProcess::place` and a request stated ahead do.
   Under any other maker the request is made for its id.

**The full path**, in logical order (the code interleaves some steps to save work):

3. **The request is built**: `maker.make(&spec)`.
   It is built under the document in force, so the routing key is derived by the same generation that decides.

   The one call for a request (`InProcess::place`) builds none where steps 4 to 10 read no fact the building would gather.
   That is a plain single request at a place where all of this holds:
   - every scorer and the picker of its profile say they read of a request its seed and the decision's instant alone (`Scorer::reads_request`, `Picker::reads_request`).
     A stage that does not say is taken to read the request, so a host's own stage and a plugin's are;

   - the profile draws first for every request, leaves no placement to a sessions rule's assignment, holds no scope of a decision, declares no need beyond load reports and has no filter beyond the health tests;

   - its binding plans single requests, asks no fact of the request in its `match`, states no sessions rule, and names no shadow, no canary and no source of a routing key;

   - no single decision of the document reads cache affinity (step 6).

   Of the built-in stages the `power-of-two` picker and the `least-load` scorer say it, so the `power_of_two` preset is decided so.
   The steps then run over the request's *bare facts*: the model, the phase, a seed drawn as a built request's is, the budget, the prompt's size in tokens, the length of its text in characters and in bytes, and the request's id.
   At one seed the decision names the same workers, issues the same lease and tells each stage the same as the decision over the built request.
   Under a document where a count of sends is all that takes a lease's event, and no sample is kept, the bare decision issues no lease.
   Neither does the decision over a single request that the one call built (section 6).
   No routing key is derived, no block is hashed, no ring is asked, and the decision reads no header.
   A document that keeps a sample keeps one as on the whole pass.
   The list's value keeps the place's answer beside the profile one pick decides (5.2).
   A host's own maker states its request's seed where it builds the request, so its request is built.

   Where every single place of the document is such a place under a picker that draws two rows for every request, a count of sends is all that takes a lease's event, no sample is kept and no binding names a target source or a source of a routing value, the call asks nothing of its own maker for a plain request that states no rule of its route, as where it asks a pick (step 2).
   Under a seed drawn as a built request's is, the bare decision names the place: the first worker it names takes the request, no request is built, and the placement owes its send.
   Over a list of two workers or more, every one of which publishes its routing state available, with no ranks of a data-parallel engine, that is the draw alone: the two rows the seed draws are written, scored and put in the picker's order, and nothing else of a decision is made.
   It is asked under the size a decision asks its own draw from (step 7) too: with every row kept the draw's pick of a seed is the pass's at any size.
   Over any other list, and where that draw names no worker, the decision runs whole at that seed and its first worker takes the request.
   The worker is read once: one that leaves ready between that read and the call's answer is handed, as under a pick, and no alternate stands behind it.

   A document a binding of which asks a fact of the request in its `match` is asked that draw too, where every single place is such a place but for its match and the document's `view` lists no header.
   A match by the estimated uncached tokens is the exception here too: no request of such a document is drawn ahead of its making.
   The binding of each single place states no sessions rule and names no shadow, no canary, no label and no admission that is on.
   No single decision of the document reads who holds a prompt: under a binding that says `override: allowed`, that counts every profile.
   The call states what a match reads of a plain request with no request built: its model, its phase, its tenant, its priority band and its prompt's size.
   The binding those facts find names the profile that draws the place.
   Where the draw is not asked, the decision runs whole over the same facts, under the same binding.
   A request no binding takes is built and declined as before.
4. **The binding.**
   The first binding in document order whose model pattern and phase match gives the plan and the profile.
   No match is a refusal, `PolicyDeclined`, naming `binding`.

5. **Short answers for a routing key.**
   A request with a routing key may be answered from the key's pin in the session table, or from the workers its key reaches on the ring its host lends.
   Only the records of the workers the key names are read.
   On the first ask of the engine's own call the ring's answer is its first worker alone, for a request that states no rule of its route under a document where nobody reads a decision's best rows: that call sends to the first target or decides again.
   One record is read.
   The ring is asked for that one worker, and its walk ends there: the answer stands whatever the ring names behind it.
   A request that keeps its key's worker over the overload veto reads on in one case: where that worker is over its thresholds, the workers behind it are read until one is not.
   A host's scorer has that bound where it writes the walk held to its most (`Scorer::own_by_place_most`).
   Where the call cannot send to that worker, the ask is none of the call's three decisions: three follow it, so the call reaches no fewer workers than three answers of four do.
   Every other caller is answered up to four workers.

6. **Cache affinity.**
   A profile that reads which worker holds the prompt's beginning has those workers named before the pass, unless it is named no row, as one that shows its rows to a plugin is: such a profile is handed a column that says of each worker what it holds.
   After the pass the prompt can be stored for the first target the request's caller sends to, and for none where it sends to none.
   Under a tree index a request that is named its rows and that no tree decides stores no prefix (section 4.5).

7. **Records.**
   One `Candidate` for each worker is written into the thread's buffer.
   Over a list of 16 workers or more, a profile whose picker draws first (`random`, `round-robin`, `passthrough`, power of two, `best` with a sample) has only the drawn workers' records written.
   A profile whose picker draws two workers and compares them draws so from 8 workers on where every profile of the document is of that kind and its filters are one test of a worker's record; beside a profile of any other kind it draws so from 16, and under `power-of-two` a list that holds the ranks of a data-parallel engine is decided over its engines at any size.
   Under 16 it draws only where no filter refuses a worker: the request names no worker tried or excluded, is held to no places and stands under no veto of its host, and every worker of the list publishes its routing state available; a request with a session key is not drawn under 16, and neither is a list that holds the ranks of a data-parallel engine.
   Every other decision under 16 has every record written and is the whole pass's.
   The two workers such a draw hands out are the two the whole pass hands out for that seed, in that order; a worker whose state moved since the list said so ends the draw at once where the draw asks about it, and the whole pass decides as if nothing had been drawn.
   A prefill and decode pair whose two sides both pick of two is decided on a draw of each side: the two records each side's draw names are written, and the pair is the one the whole pass names for that seed.
   A pair whose two sides pick under `random` or `passthrough` is drawn so too, from 8 workers a side, under a binding whose own pair rests (nothing its decision runs reads a count a worker object holds): the prefill side's one record and the decode side's four at most are written, with no read of a worker object, and the decision's targets and trace are the whole pass's.
   Its host's admission answers ahead of those records, so both lists are asked again behind it: a worker that turned not available meanwhile leaves the pair to the whole pass.
   A pair is drawn so only where each list holds 8 workers or more, in any document (a pair's pick of two keeps that floor beside a profile of another kind, where a single request's draws from 16), and no ranks of a data-parallel engine, and every worker of both lists publishes its routing state available; where the request states nothing beside its two lists (no session key, no worker tried or excluded, no place, no held decode, no veto of its host); where each side holds one partner class and the host's admission refuses no place of either list; and where the document names no shadow and reads neither signal cells nor affinity.
   Every other pair has every record of both lists written.
   Behind a draw its host's admission refused, that prefill list's pairs are decided whole for a tenth of a second of the host's clock.
   A request whose session key holds no pin is decided on a draw too, where its sessions rule leaves a new key to a profile whose picker takes turns and whose filters are one test of a worker's record.
   The worker the list's counter points at has its record written first, with no turn taken.
   Where the filters keep that worker, the workers the draw then takes have theirs written, and so has a worker that another request claimed for the key meanwhile.
   Where they refuse it, or the worker the draw's own turn lands on, every worker's record is written (decision 15).
   For a request held to places no worker is drawn first.
   Where its profile is one that draws and its filters are one test of a worker's record, over a list of 16 workers or more, and its places are a third of the list or fewer, the records of the workers at its places are written and no other worker is read: every stage of such a profile reads one record at a time, and the pass opens with the places.
   They are written over the records the thread wrote for its last decision that read the whole list, so the first such decision of a thread, and the first behind a new snapshot of load reports, writes every worker's record.
   The decision still looks at every record in two places.
   Where a hard filter refuses every place, its rule asks whether any worker is over its thresholds or doubted.
   For a caller that reads the first target alone it asks whether every report is current.
   A worker at no place answers by its older record, and that moves neither answer under such filters: a veto is lifted for a place only where the place's own record carries it.
   A host's own hard filter may answer otherwise there, so a profile that holds one has every record written.
   A record written on its own costs about twice a record of the whole write, so a request held to more of its list is written whole.
   For every other request held to places every worker's record is written.
   Under a binding that names a shadow every worker's record is written, for the two decisions.

8. **Filters.**
   Each filter removes records.
   If a filter leaves nothing, the binding's rule for a list wholly over its thresholds may still pick among the workers the overload filter removed.
   Next the rule may pick among the workers their liveness flag keeps out, whether or not the binding sheds.
   A binding that sheds keeps the overload filter in that pick, unless the host lifted the overload veto for the request.
   The rule lifts nothing harder: a veto the host holds (`Constraints::held`), an open breaker, a worker that is not ready or is draining.
   Otherwise the decision is a refusal that names the filter: `Saturated` for the overload filter, `NoEndpoints` for any other.
   An encode request's encoders enter a rule of their own.
   Where the overload filter leaves none of them, the refusal is `Saturated` under a binding that sheds, and a gateway answers its client by its own lines behind it (section 9.2).
   Under one that steers the encode pass reads the encoders once more with the overload veto lifted, and places the items among them.
   An encoder that is open under the veto keeps it standing for every other.
   So classic may still send an item to an encoder over its thresholds where the engine does not.
   That is beside an open encoder that serves no pair classic can place (section 9.2).
   A single request with a routing key keeps its key's worker over the overload veto, beside free workers too, where its binding does not shed, the plain ring alone places its profile and every worker it may take is a single worker.
   A sessions rule adds conditions of its own.
   Over workers of another role the veto stands, and the key passes on to the next worker its ring reaches.

9. **Scorers and the picker.**
   Each scorer scores the survivors.
   The scores are combined by the document's weights.
   The picker orders up to four targets.
   No target is a refusal, `PolicyDeclined`, naming the picker.
   A scorer that writes fixed levels and whose weight outweighs every stage behind it is a rank: the workers at its top level come ahead of every other worker.
   Where every worker holds a current load report and the picker takes the best score, a decision may ask the stages behind a rank of the workers at its top level alone, while those are at most half of the survivors and each of those stages orders a part of the workers as it orders them among all.
   A decision that reads every worker of a list of 16 or more does so where they are four or more.
   The first decision of the one call (`InProcess::place`) for a single request does so where they are one or more, at any size of the list, and names them as its targets: one to four workers, and none behind them.
   One worker at the top level is that decision: no stage behind the rank is asked of it, and no picker.
   That call reads its first decision's first target alone: it sends to that worker, or gives the decision up and decides again.
   So under `cache_aware` a prompt's one holder under its spill gate is that decision's one target.
   Every other decision is named up to four: a later decision of the call, a request that states a rule of its route, a request its binding's canary decides, a document that names a shadow, keeps a sample of its decisions or holds a stage that takes a lease's issue, and every other entry of the engine.
   Four things follow, for that first decision alone:

   - Where the call can send to none of that decision's targets, it pays one decision more, and one lease given up where the document issues one.
     A first decision that named fewer than four workers is none of the call's three decisions, as a ring's first worker named alone is none (step 5): three follow it, so the call reaches no fewer workers, and fifteen at most.

   - The stages behind the rank order two workers or more in front among themselves.
     Two holders whose waits meet in one score beside the whole list's are ordered by their waits, where a decision over every worker draws between them.

   - A stage that says it orders a part of the workers (`Scorer::front_wise`) is not asked where one worker stands at the top level.
     A host's own stage gives up two words there: its tie band, under which a draw among the workers inside the band could follow, and its word that it must be asked of every worker, under which four targets came with the same first.
     The stock load stage says neither of one worker that holds a current report.

   - Where every worker's expected wait lies within one microsecond, not all are equal and a prompt's one holder waits the longest, that decision names the holder.
     Every other decision draws there between the holder and the workers of the shortest wait.
     Classic's `cache_aware` names the holder (`select_final_from_affinity` in `model_gateway/src/policies/cache_aware.rs`).

10. **The lease.**
    If the decision is a pick that has a lease (section 6), the engine issues it and tells the stages, unless a sessions rule keeps the pick from them.

11. The answer is the decision with its lease.

**A retry** names the workers it tried and takes the full path.
How its tried workers are widened:

- Where its list holds several workers of one engine, the ranks of a data-parallel engine, the engine over worker lists names every worker of a tried worker's engine as tried before the key's pin is read and the filters run.
  So `not-tried` passes the whole engine over while another worker is left, and hands it again where none is.

- A tried worker the list no longer holds names itself alone: the list does not say which engine it was a rank of.

- A pair's retry is widened the same way, each of its two lists by its own engines, and an encode request's over its three.

Under a document whose every profile is the built-in `round-robin` alone, a single request's retry is asked no draw.
Over a list whose every worker is available, no record is written and no worker is read for it.
The workers it has not tried take their own rotation's turn, read off the list's fixed rows.
Over any other list of 16 workers or more, every record is written at once and the full path decides.
The answer is the full path's either way, to its targets and its trace.

Every other retry is decided as a first attempt is, by the full path where its draw keeps nobody.
That is a retry under a document that holds a profile of another kind, and one under 16 workers over a list where a worker is not available.
A retry held to places takes the full path.
So does one whose host excludes a worker or states a veto, and one over a list of ranks.
A `round-robin` profile that holds a scorer, or lists no `not-tried`, is of another kind too.

A decision that panics is caught, counted and answered as refused.
It never takes the host down.
A stage that panics at a word of a lease, its issue among them, or at a change of membership is held and counted apart: the request keeps its decision and its lease, and a registration, a removal or an apply goes on.
A gateway shows both counts and the count of its upkeep's panics at each scrape of its metrics endpoint, as the series `smg_policy_faults_total` by `kind`: `decision`, `event` and `upkeep`.
A controller shows the same series on its metrics page, counted on its store's one engine, so a count outlasts the document it rose under.
Its `event` is a change of membership alone: a controller holds a stage's panic at a word of a lease under catches of its own, and counts it in series of its own.
Where such a panic unwinds the decision that told the word, as at the issue of a single's or a pair's lease, the request is answered with no decision.

A request whose host hands no list (`WorkerLists::None`) is decided over no worker: it is shed with no endpoint under the stage `none`, and its trace names no profile.
A controller hands none for a model no worker serves, and for a gateway that dials no worker of the model's list.

What one decision writes:

- the thread's own buffer;

- on the short path under `round-robin`, over a list that holds a worker, one atomic add on the list's counter.
  Where no worker of the list is eligible, one step back, and the full path's own add where it draws the turn;

- one atomic add for the lease id of a pair, an encode request's pair too, or for each run of 64 ids a thread takes for single requests, where a pick has a lease (section 6).
  A thread takes a new run too where it issues a single request's lease under another document than its run was taken under, and the ids left of its old run name no lease;

- a session pin, where a sessions rule decides;

- the sample's ring, for a decision that is kept (decision 7);

- the record of sent prefixes, where a cache-affinity profile decides;

- once for each new load snapshot and list, the converted load reports, which allocates.

On the short path a decision allocates only for what is kept for later decisions, among it:

- the calling thread's reference of the document in force, where the thread kept another document or none;

- a list's value, where the decision asks the list ahead of any task of the engine (section 5.2);

- the model's name, which a list's value keeps beside the profile one pick decides;

- the calling thread's list of the eligible workers, where the engine reads the list once (step 1);

- the sample's ring, at the first decision a document keeps (decision 7).

The one call (`InProcess::place`) allocates once more for the pick it places, where that pick is leased, on either path: the guard of its lease.
Its placement keeps the guard behind a pointer and frees it at the request's end (section 8.2).
A pick that owes its send under no lease (section 6) costs one allocation as well: the room behind the pointer of its placement's encoders keeps the send.

A draw that looked up load reports counts them toward its list's conversion where it takes the list's claim, which it tries and never waits for.

### 5.7 One engine **[partly]**

Main has one engine, `InProcess`, behind the trait `DecisionEngine` (`engine/decision_engine.rs`).
It implements a second trait, `Decides`, for each maker that lends its lists (`LendsLists`): the two deciding entries stand there.
It decides over its host's worker objects, read in place.
It keeps no lease: the host hands the lease back with each event.
This document also calls it the kept engine, its name while a second engine stood beside it.

A second engine stood beside it: the store-backed engine, also called the old engine here.
It decided over records copied into the policy store and kept its leases there.
Its type is deleted, a step of stage 4 (section 16).
The store's copies of the worker data that only it read are deleted in the steps behind it (sections 10.2 and 10.3).
A controller decides a pair at its prefill, its decode call and an encode request that carries its items over worker lists too (decision 5).

The types the two engines shared stay where they were moved ahead of the deletion: `Request`, `DecideOutcome`, `DecisionRefused` and `DecodeRefused` in the trait's file, and `Said` (section 6) beside `Lease`.
`GatewayId` is still defined in the store.

### 5.8 What changes in the engine **[partly]**

- It honours what it once refused: an encode request's pair held to some workers of its two lists, and its encoders held to some of theirs (`EncodeLists::decide` decides the request among the places its host states for each of the three lists, section 5.4, which is built); an encode request's demands, its pair's kept a side at a time as a pair's are kept and its encoders' by the encode pass, in classic's order of refusals (section 5.4), which is built.

- The request fields that only the old engine's host fills leave with it.
  `model_fingerprint` has yet to go.
  Another, `session_counted`, stays, which is built: by it a host says that somebody counts a key's requests on each worker, and a sessions rule with a cap asks nothing more of it.
  Where that count stands on a worker object is the request's maker's to say (`RequestMaker::session_counted_under`, a provided method): under the key's text for a host whose own load guard counts, and under the session's number for a controller, which counts by the leases it holds (10.2).
  `Constraints::pins`, the session pins a host kept outside the engine, is removed with its trait `PinSource`: no host lent any.
  A session's worker outlives a document on the same engine object, which is built.
  The call that puts a later document in force there shares the engine's table with the new document's engine (`Engine::share_sessions`, section 5.1).
  A controller's store makes that call on its one engine object, so a session's worker outlives a document there too (section 10.2).

- The trait's method that the kept engine answers with a constant, `decide_encode_pair`, is built or removed.
  It is removed, and the guard's maker of that name with it, which is done: a host asks the engine's own entry with its three lists (`InProcess::decide_encode_at`) and holds the answer (`DecisionGuard::holding`).

- The record of sent prefixes leaves the single decision.
  Under a tree index that is built: no decision that is named its rows reads or writes it there, a request of a side's phase asked alone among them, but one whose prefix stage reads an accounting time, for a model whose index holds a block (section 4.5).
  The two trees a request is then decided in are the host's own, lent (section 4.5).
  The record has not left a side of a pair, nor a single decision handed its column whole: a tree's match fills no column yet.
  Under a hash index it has left a request decided inside a placement map its host lends: that map names it alone, whatever the index holds.
  Another decision can still read it there.

`signal_cells` stays, and it is built for a single request: where the request's profile or its binding's shadow reads a named signal, the engine fills the field itself, whatever cells its caller put there: from the reports of the load snapshot the decision holds, and with none under no snapshot.
The cells are the list's own where the list holds the cells of the decision's snapshot.
Where it does not, the decision converts the list's reports, ahead of a routing key's short answer too, and the decisions behind it read what it left.
A decision that is not the one to convert writes cells of its own and waits for nothing: another holds the list's claim, or it began no later than the one whose cells the list holds.
A row that is one rank of a data-parallel worker reads its own rank's values.
A worker object that stands for several ranks reads one value a name: its ranks' values made one as the signal's `across_ranks` says, under the oldest sample among them.
The worker crate's report states each rank's own sample instant, so a rank that stopped reporting ends the worker's value at the signal's `max_age_ms`.
The report is read where it lists as many ranks as the object's registration states it stands for, its width with no rank of its own: a pushed report counts the rows it holds, so the object's word is what says a rank is still to report.
A report of several ranks is read of no other object, and a report that lists fewer ranks than it counts gives no value.
A report of one rank is read as the worker's whole, so the first record of an object of several ranks stands for it until a second rank's record.

A pair is lent them a side.
Where the prefill profile or the binding's prefill shadow reads a named signal, the prefill side reads its prefill list's cells, and the decode side reads its decode list's where the decode profile or the binding's decode shadow reads one.
Both are of the snapshot the decision holds, and a decode decided again reads those of its own call.
The pair's pools carry each side's cells (`PairPools::prefill_signal_cells`, `decode_signal_cells`), so the request is not copied.

An encode request decided over its three lists is lent them a side too.
The two sides of its pair are lent as a pair's first decision's.
Its encode side reads its encoder list's cells (`EncodePool::signal_cells`) where the encode profile of its pair's binding reads a named signal: that side runs under the binding the prefill lookup resolves to, whatever binding covers the encode phase first, and the engine's answer for an encode decision carries that profile's needs.

## 6. The lease and its events **[built]**

A lease is the engine's note that a decision's request is on its way.
For a single request it exists only where the document takes a lease event.
Where a stage takes one, every pick has a lease.
Where a count of sends is all that takes one and the document keeps no sample, a single request the one call decides has none, with no request made (section 5.6) or with the request the call built: its placement owes its send.
`sent` counts that send in every count of sends in force, by the function a lease's dispatch counts it by, with the same worker, rank, instant and size.
A count that credits a send's remainder (`spill.uncached_credit`, or an admission's load limit of `sent.uncached_tokens`) reads one thing more of a dispatch, what the decision says the worker holds.
A send owed under no lease states that share too, so a request the call built holds no lease under such a count either, and a count of a later document that credits a remainder counts what is left of it.
Under an admission whose load limits take the sends, the counts and those load limits may be all that take a lease event, in a document that keeps no sample.
There the place one pick decides for a single request the one call places has none either, and neither has a decision of that call with no request made.
The binding of the place one pick decides names no admission, or one that states limits alone, whose charge the pick is made behind.
No binding that names an admission has a decision with no request made.
The placement owes its send, which the load limits take by its worker.
A request the call built keeps its lease there, as a request whose binding names an admission with a load limit does.
Every other pick of a document whose counts alone take a lease event has a lease: a pair's, a request decided beside a shadow profile, and the pick of a host that takes its own decisions.
Where the session table alone takes one, a pick the table is told nothing of has none, a request with no session key among them.
The short path's pick is one of them (section 5.6).
A request that follows its key's settled pin on the short path has none either: its placement owes its send, which tells the table what a lease's dispatch tells (section 5.6).
A pair's first pick has one where a stage or a count of sends takes a lease event, where the session table takes one and the request states a session key, or where its request states a later decode.
An encode request's pick always has one.
On a controller every pick it answers has one on file: the leases on file are its count of requests in flight (section 4.2).

```rust
// tracking/lease.rs
pub struct Lease {
    pub id: LeaseId,
    pub kind: LeaseKind,
    pub side: Side,                      // Single, Prefill, Decode or Encode
    pub target_index: u8,                // which target of the pick it books
    pub booked: WorkerId,                // the worker it books
    pub generation: u64,                 // the document generation that decided
    pub session: Session,                // the request's session
    pub session_verdict: SessionVerdict, // copied from the pick
    pub issued_micros: u64,              // its decision's instant on the host's clock, 0 for none
    pub tokens: u32,                     // the token count the request stated, 0 for text alone
    pub chars: u32,                      // its text's characters, which `bucket` books by
    pub bytes: u32,                      // its text's bytes; `prompt_size()` as the facts'
}

pub enum Said {
    Dispatched(Dispatch, Instant),         // the request was sent to a target
    Completed(Outcome),                    // one side ended, with its outcome
    Released(Option<Side>, ReleaseReason), // given up before completion
}
```

```text
decide ──> lease issued ──> Dispatched ──> Completed
                │                └───────> Released (client gone, send failed, worker removed)
                └── never dispatched ──> Released when the host drops its guard
                                         (a controller releases one on its file 5 s after issue;
                                          a pair's decode side behind its prefill, at least 5 s
                                          after that prefill's end; no side of a pair while its
                                          host's encode is out)
```

A controller's deadline is the time to name a lease's first dispatch.
A host that sends a pair's prefill first sends the decode side issued with it when that prefill has answered.
So the file holds that side while the prefill is dispatched, as its booking stands in a gateway's own process.

The side has a whole deadline from the file's first pass behind the prefill's end.
A side that still waits is released at the first pass past that deadline.
A sweep passes over a file whose decider works, so neither pass has a latest time.
A side a decode call issued keeps the call's own deadline.

An encode request's host sends its items to their encoders first, and the pair when that encode has ended.
A host can say so: a `Dispatched` that names the encode side of the pair's lease.
The file then keeps the lease while its prefill waits, and no pass ends a side of it.
That holds with the decode issued beside the prefill, and with the decode chosen.
The word dispatches no side, books nothing and reaches no stage.

The hold ends at the prefill's own dispatch, at a release, and with the lease's gateway.
It has no bound of its own, as a dispatched side has none.
The crate's client says the word where it places an encode request by its controller's answer (`Asked::place`), so its host says nothing more.
In a host's own process no deadline runs, and nothing is said.

A host can send a request later than that deadline: it waited for something ahead of its send.
The release stands, and the file remembers a lease that release took off the file: a single's, or a pair's with no side in flight.
It remembers one for 120 seconds from the release, and the last 4,096 such leases at most.
A dispatch said in that time files the lease again (`store/memory/remembered.rs`).
Each side that waited is issued again and books its worker, and the stages hear that issue first, dated at the read of the dispatch's frame.
A pair is filed again by its prefill's dispatch, and the counts of sends take its decode at that issue (Decision 16).
A pair whose prefill had ended is filed again by its decode's dispatch: a decode sent later than its own deadline behind that prefill's end.
From there the lease lives and ends as any lease on file.
Past either bound the dispatch names no lease, and the request runs uncounted.
A release or a completion that names a remembered lease finds none, and ends what the file remembers of it.

A pair with a side in flight stays on file by that side, and the file remembers it too, inside the same two bounds: a decode a call issued while its prefill is held, or a prefill whose decode was sent first.
A dispatch of the side the deadline released takes that side up again on file: it is issued again, books its worker and is dispatched, and the stages hear its issue first.
Where the side in flight ends first, the lease leaves the file and is remembered as it left, so the dispatch files it again.
A release or a completion that names the released side says no send of it will come.
So does an end of the whole lease: a release of both sides, a record filed over it, or the end of its gateway.

One pair is not remembered: a pair with a side its host released as abandoned leaves the file as it did.
A lease filed again is told by that state.

The engine stores nothing about a lease.
The host keeps what it was handed and hands it back with each event (`DecisionEngine::say`).
The crate has a guard for that, `DecisionGuard` (`tracking/decision_guard.rs`): it holds one decision's lease, has `dispatched`, `completed` and `released`, and releases at its drop.
A controller keeps its leases in a file.
It lends a lease back from that file in the guard's form, so one rule tells a lease's events under either host (`lease_events::single`, `lease_events::pair`).
The host says who hears.
Behind a new document the stages that document kept of the ones that stood at the issue hear a lease's events of the kinds they name, and no stage it built new but for the part of one that hears on for a plugin (section 5.1): in a gateway's own process and on a controller alike.
Every count of sends in force takes the dispatch (section 5.1).
A file meets events no guard says.
An end is told once for each side of a pair that is still live.
A release of a decode side behind its dispatch names the worker that side went to.
It states the side's claim only where the side claimed that worker: behind a dispatch on another worker a release takes back no claim.

The session table knows a claim by its worker and by the instant its lease was issued under (`Lease::issued_micros`, the decision's `now_micros`).
An event of a lease takes back the claim that carries the same instant.
A later decision's claim on the same worker is dated later, so a refusal told late leaves it: the session's pins stay as that decision wrote them.
The crate's guard and a controller tell each dispatch and release of a pair under its first decision's lease, so a decode call there dates its claim by that lease.

A dispatch and a move at the cap write nothing into the session table when dated before the oldest date a decision read the key's current life under.
Neither does a decode call's date where the call's own instant is that old.
A pair's decode call reads under its lease's date.

A claim or a dispatch makes a key's entry where the table holds none of the key and has room, as behind a sweep at the key's end.
No read began that entry, so it has no such date: no word is dropped there as an older life's, and each is taken in the order it comes, as a gateway's sticky map takes each write.
An entry a claim makes takes its end and its recovery from its decision's rule, at that decision's instant, so a read before that end finds its pin.
An entry a dispatch makes takes neither: a decision's read finds no pin there, and the first read that writes the key starts it over.
A claim reads the pins as they stand, so a decision that read the key before can follow a pin written there.

A pin a gateway states behind a change of leader makes a key's entry too (section 10.1), where no life a decision began stands and no claim holds the key.
That entry has an end, so a decision's read finds its pin, and no read starts it over while the end stands.
It keeps no reader's date for that whole life: no word is dropped there as an older life's, and the key gives no room back.
A decision's read of it stands as a pin stated at the read's instant: a pin stated for a later request is written over it, and one for an earlier request is not.
A pin stated on a worker the key holds already moves the key's dates alone, as a request sent to a pin the key held does.

The table keeps the low 32 bits of the instant.
Two claims of one key on one worker that are dated alike read as one: at one microsecond, or a whole multiple of 2^32 microseconds apart.

A decode call that panics behind its claim dates nothing.
Its claim keeps the call's instant, and no event of the pair's lease reaches it.
It ends at a dispatch on its worker or with the key's idle time.

A lease that states no instant reaches a claim by its worker alone, and a stage that dates a dispatch by the lease reads it from 0.
A host that builds a lease by hand dates it by the `now_micros` of the decision its verdict comes from.
For the side a decode call issues, that decision is the decode call.

What an event does:

| Event | What the stages do with it |
|---|---|
| Dispatched | the session's pin follows the worker the request went to, unless the dispatch is dated before the oldest date a decision read the key's current life under; every count of sends takes it, whichever profile placed the request, but a pair's decode the counts took at its issue (below); scorers and pickers that asked hear it. A pick a sessions rule keeps from the profile moves the pin alone. A pin at its rule's cap moved already, to the worker under the cap that the request which met the cap was placed on: where that request was decided, or for a pair's prefill side where the pair formed (decision 13). The dispatch finds the pin there, or fronts the later target the request went to. A request placed on another worker at the cap moves no pin, and neither does a request whose key a full table gave no room. A decode call's claim may stand beside the claim its pair's first decision made for the key, with neither confirmed by a dispatch: the two are one lease's, and the lease goes to one of them. A claim a later request of the key made on the first decision's worker is that request's own, and the call's claim stands beside it as beside any pin. The lease's dispatch on the call's worker takes back the first decision's claim, and the key holds the worker the request went to, alone; a request that followed the first decision's claim ahead of that dispatch and is sent there behind it puts the pin back where it stood, while no write moved the pin that stayed. The table knows the lease by the call's worker and the claim's date: another request's dispatch on that worker reads as the lease's own where it states no instant or is dated alike. The lease's dispatch on the first decision's worker by its first pick's own word, behind a call that was taken back, takes back the call's claim. Any other dispatch leaves the two as it leaves any pin and claim, and a move at the cap onto the worker that leads the key's pins, made ahead of the lease's dispatch, ends what ties the two: that dispatch then takes back neither |
| Completed | scorers and pickers that asked hear the outcome (status, time to first token, tokens in and out, the cached part of the tokens in, duration). A plugin's record of it carries no cached part yet |
| Released | scorers and pickers that asked for it hear the reason. Under a sessions rule a commit that refused every target takes back the pin its decision claimed, and so does a release that says a late decision. Each does so on each side of a pair, and takes no pin a later decision claimed on the same worker. A pair's later decode, issued no lease, gives its claim back with its prefill, or with a release that names it alone: a controller's file tells that word, and a request's guard says none for a later decode its host gives up by name. On a controller's file a side a decode call issued stands in that later decode's place, and the release that ends the issued side gives the first decision's claim back as well where the call went to the decode that decision claimed |

A count of sends takes a send at its dispatch.
A pair's decode it takes earlier, where the side's issue is told: with its prefill at the pair's first decision, or at its decode call (Decision 16).
A host can pick a pair's decode and send it one prefill later, and the pairs decided meanwhile read that decode in the count.
A decode that stood chosen is counted at its dispatch, and so is one sent to another target than its pick's first.
A decode that is issued and never sent stays in the count until one of the ends below.

A count of sends holds a send until one of four ends: a load report of the worker sampled at or after the send (later by `sent_report_delay_ms`, where the profile sets it), the age `sent_ttl_ms` where the profile sets it, a membership change the count is told, or the rank's far bound.
The changes that end a worker's sends are its removal, its replacement under another id and, where a controller's store tells it, a change of its data-parallel width.
A list of the ids that stand (section 8.1) ends the sends of each worker it leaves out.

A rank folds what stands past 8,192 entries: its newest sends keep an entry each, and one or two folds hold the older ones.
A fold is dated at its newest send.
A folded send counts on, and a fold's sends end together, when a report or the age reaches that newest send.
Classic's history folds by the same rule (Decision 16), and the two part in these places:

- A rank whose folds hold 49,152 sends folds no more: where it would fold, it lets go the oldest sends outside its folds, down to 8,192 of them.
  Classic counts on.

- Sends that two threads date at one microsecond fold in the order of the threads' lanes, where classic folds them as they were booked.
  A copy keeps each send in its lane, and so folds as the rank it copies.

- A read that releases through the clock's origin reads as one of no report and seals no fold: its report was sampled there, or no later than `sent_report_delay_ms` behind it.

- A read that crosses a rank's first send past 8,192 can count that send and leave the fold's seal to the next read.

- A send can land behind a read made after its date: classic dates and books a send in one step.
  Such sends, where dated before a sealed fold's newest send, join that fold: the oldest first, one for each entry the rank holds past 8,192, while the folds have room.

- A fold that such sends joined can end sooner or later than classic ends the same sends.

These limits stand beside those places.
Each stood before the folds, the last at 57,344 threads:

- An instant is a whole microsecond, so a report reaches a send dated later in its own microsecond.

- A decision that reads a rank while it lets sends go can price the sends of no stated size among them at no tokens, for that read.
  A rank lets sends go at a release, and at its far bound at a settle.

- Two ranks whose waits round to the same 32-bit float tie.

- A send's size is held under 2^31 tokens.

- The word that counts a rank's sends has room while fewer than 7,168 threads record a send into that rank at one instant.

A sessions rule places some requests alone, behind the profile's filters and with no scorer or picker of the profile asked: it follows a pin of the request's key, or its own assignment places the key.
The rule says whether such a request is the profile's own (`rule_placed`).
Under `told`, the default, it is: the stages that name them hear its issue and its dispatch, every count of sends takes it, and its prompt is recorded as behind any pick.
Under `untold` it is kept from the profile: no stage hears its issue or its dispatch, no profile's count of sends takes it, and nothing takes its prompt: not the engine's record of sent prefixes, not a lent tree, not a lent placement map.
Where an admission with a load limit is on, the admissions count its send in a count of their own, which their load limits alone read.
A load limit reads that count as it reads a profile's count of sends: less each send whose request has ended ([the admission step](admission.md)).
The session's pin still follows its dispatch, and its completion and its release are told as any request's, so a stage matches an end by the lease's id.

The routing settings write `untold` for the sticky override's rule alone: a gateway's sticky map keeps a request it places from the gateway's policy.

The engine keeps the word on the pick, and one function reads it (`lease_events::stages_hear`) wherever it is asked, among them a single's lease words, the record's two writes, a pair's two writes behind its pick, the tree's store, and the hand-over of a pin followed by its own row.
Such a pin that is the profile's own goes through the lookup that names a request's holders with its answer made, so its prompt is recorded as a pin's the whole decision follows, unless the record of sent prefixes was told to forget a worker, or told the workers that stand, meanwhile: the pin's worker may be gone, and the prompt is stored for no worker.
A controller asks the same function where it files a single request's lease, and keeps the answer on the lease's record (`LeaseRecord::untold`).
Where the answer is no, no stage hears that issue, and the dispatch the controller tells off the file moves the session's pin and reaches no stage and no profile's count of sends.
Its decision is the engine's own, so its record of sent prefixes follows the word too.

Each side of a pair is placed by a decision of its own, under its own session, so the rule may place one side alone beside a side its stages placed.
A pair's pick states a word for each side: its own for the prefill side, and its pairs' for the decode side (`Pair::decode_placing`).
The same function reads the side's word at a pair's dispatch, at its two issues and a later decode's, and at each side's write of where the prompt went.
A decode asked again states its own word of the decode side.
Where it names the decode its pair holds, by worker and rank, it keeps that pair's word: the decision that put the request there stands, and the call placed nothing, whether it followed the claim that decision made or its own stages found the decode again.
Its pick keeps the first decision's word of the prefill side for its guard and its host: the stages that hear the decode's issue are handed the pick ahead of that word.
A controller's file keeps a word for each side of a pair: the record's own for the prefill side, and the decode side's with that side.
So a controller tells each side of a pair by its own word, as a host that holds its decisions does.
It takes a document whose rule states `untold` under `pd-pair`.
No wire and no replication entry carries the word yet: a lease that a stock controller restores from a gateway's hello pages reads as one its profile was told of, each side of a pair's too.
The store's restore door files a record as its caller wrote it, and a pair's decode side with it.

Under the `epd` plan a rule runs on the pair's two sides the same way and places no item.
An item is placed by its side's policy, and the encode phase takes none of the rule's needs.
A host that decides in its own process names each side's count of the key's requests for an encode request as for a pair.

A controller takes a rule under `epd`, with a cap or with none, whichever word it states of what it places: an encode request's pair is filed as a pair's is, each side under its own word.
Under a cap its encode request's rows name each side's count by the leases it holds.

An encode request's pick states each side's word as a pair's does, also where the encode pass admits a side in part.
An item that is shed, queued or finds no encoder turns the request away behind its pair.
The encode pass then takes back the claims that pair's decision made for the key, each side's under its own session (`Engine::decide_encode_pair` in `engine/framework/encode.rs`).
The key's next request is placed again.
Decision 13 records how classic differs there.

A rule under `pd-pair` covers both sides, or the one side its `sides` names (`prefill` or `decode`).
Under `epd` the field names the sides of the plan's pair the same way, and the rule covers no encode side.
A side it leaves out is its profile's alone.
The rule reads, claims and writes no pin of that side's session.
A decision that places the side states the stages' word, a decode asked again apart (the next paragraph), and the side's shadow runs as under no rule.
One test holds it, where a side asks whether its rule places it (`Engine::places_side`).

Through the engine over worker lists, a decode asked again may name first the decode its pair holds, by id and rank.
Its list then keeps that pair's word of the decode side, on its alternates too, under whichever document the pair's decision ran (`Targets::decode_placed_as`).

The check refuses four shapes of the field, each by the field's path:

- a list under the single plan;

- an empty list;

- a side named twice;

- a name other than `prefill` and `decode`.

A fifth shape is a list that leaves out a side whose picker leaves the placement to the rule.
It is not in this build, by the path of that side's profile: a binding holds one rule.

The engine over worker lists keeps its session table across documents.
A document that takes a side out of the list leaves that side's pins there.
The rule that left the side out follows and renews none of them.
The sweep forgets each once its idle time has run out, as it forgets any pin.

The routing settings name a side for two pairs.
With the sticky override on, a side under `consistent_hashing` reads the routing key itself.
A gateway's sticky map leaves that role to its policy, so the override's rule names the other side.
And `manual` on one side of a pair has its rule written with that side named: the other side is placed by its own policy, as a gateway's routing places each side by its own.

The settings still refuse three pairs:

- `manual` on one side with the override on the other, which needs two rules on one binding.
  The refusal names three ways out: `manual` on both sides, `consistent_hashing` in its place, or the override off;

- `manual` on both sides under settings that differ as written: the two sides name two values, and the document holds one for every side;

- `manual` or `consistent_hashing` on one side with `prefix_hash` on the other, where the override's header list leaves the routing key header out: the two sides then read two lists of key sources, and a binding names one.

The session table takes no new key once it holds 4,194,304 keys.
A request of such a key is placed with no pin, until keys leave the table.

Upkeep, about once a second (`sweep`): expired session keys are removed, and the record of sent prefixes gets a bounded step of clean-up.
A record leaves the engine's map once no list's table holds it and it holds no worker's place.

Under the follow of a host's registry a record no table holds leaves with its places too, once no worker that stands states its model as its own or lists it by the id of a model card: the follow asks the registry behind its own step of the upkeep, and a record a table took during the ask stays.

## 7. The ten built-in policies **[built]**

Each classic policy name has a preset in the crate.
Every preset starts with the filters `healthy`, `not-overloaded` and `not-tried`.
In a pair, the prefill side adds `has-capacity` and the decode side adds `has-room`.

| Policy | Scorers | Picker | What it remembers between decisions |
|---|---|---|---|
| `random` | none | `random` | nothing: it draws from the decision's seed, and the one pick from the calling thread's own draw sequence |
| `passthrough` | none | `passthrough` | nothing: the first survivor |
| `round_robin` | none | `round-robin` | one counter for each worker list, which the one pick and a first attempt's whole decision both turn, at every list size; in a fixed table, one rotation for each set of surviving workers, which a refused turn, a retry and a request held to places turn (each names a set by its rows, so one set turns one rotation), and one for each pool whose draw is handed no list counter |
| `power_of_two` | `least-load` | `power-of-two` | a count of sends (section 6) |
| `least_load` | `least-load` | `best` | the same |
| `consistent_hashing` | `consistent-hash` | `best` | nothing where the host lends its ring and states the request's place; else one hash ring, of the workers its decisions have read; a request with no routing key and no client's value draws from the decision's seed, and its one pick from the calling thread's own draw sequence, eight draws at most |
| `prefix_hash` | `consistent-hash` by the routing key, else by the prompt's first 256 tokens, with a bounded-load rule; `least-requests` | `best` | the same ring |
| `manual` | none | `manual`, with a sessions rule | routing key to pinned worker, with an expiry; a request with no key draws from the decision's seed, and its one pick from the calling thread's own draw sequence, eight draws at most |
| `cache_aware` | `warmup-slice`, `prefix-affinity`, `kv-pressure`, `least-load` | `best` over a sample of 16 | the record of sent prefixes; the warm-up counters; the dispatch count of `least-load` |
| `bucket` | `bucket` | `best` | for each model, the ranges of prompt sizes each worker takes, and a time window of booked tokens; a single request draws from the decision's seed, and its one pick from the calling thread's own draw sequence |

Whether each preset gives classic's answer is section 13.

## 8. What a host does

This is the contract between the engine and the program that embeds it.
The gateway and a controller keep it differently on main.

- **At start.**
  The gateway takes steps 1 to 3 of section 8.1's start.
  It hands no lists yet (step 4).
  A controller takes step 3 alone: its holder lends each role's list with its cell (section 4.1).
  Its store builds one engine object at its start, with no hand-over but the index of cache events the controller lends it (section 4.6), and puts each document it applies in force on it (section 10.2).

- **For each request.**
  The gateway makes the one call of section 8.2 and keeps the placement.
  A controller states worker ids of its own and keeps no placement: it calls the entry that issues nothing and files its own record.

### 8.1 On main today **[built]**

A host's start has these steps.

1. **It starts the engine with its own data, once.**
   The call is `InProcess::start(spec, WorkerData::of(registry, loads, cache_indexes))`.
   It builds the engine from the document and takes three things of the host:

   - its worker registry (the host implements `Members`, and the worker crate's registry is one);

   - its load monitor's channel;

   - its indexes of cache events (the host implements `CacheIndexes` and `CacheIndex`).
     The same hand-over also lends the host's two trees, where it keeps them (`CacheIndexes::token_tree`, `CacheIndexes::string_tree`), and under a hash index its placement map (`CacheIndexes::placement_map`).

   A host with no load monitor or no index says `None`.
   The call answers the engine, which lives as long as the process, and the engine's own task.
2. **It spawns that task, once,** on a runtime of its choice, which needs its timer on.
   The task does five things:

   - it runs the upkeep once a second;

   - it keeps the newest load snapshot at hand;

   - it follows the registry and tells the policies a worker that joined or was removed (the table below);

   - it tells each new load report to the policies that keep them;

   - it fills the cells of the lists the host handed, ahead of their requests.

3. **It keeps an empty cell beside each published worker list**: a `ListCell` in its value of a membership generation.
   The cell is lent with the list as a `LentList`, with `facts` where the host knows a fact of its workers that their objects do not hold.
   `PublishedList` keeps the three as one value (section 5.2).

   - A list the host never publishes again is lent with a cell of the call's own where the host puts documents in force (section 5.2, the last point).

4. **It hands its worker lists by model, once**: `engine.set_lists(lists)`, beside the start, which does not take them yet.
   The host implements `ModelLists` over its registry.
   The engine's task fills a list's cell behind the registry's word of the membership change.
   A later call is ignored.

5. **It hands its load monitor's channel again where it builds another monitor**: `engine.set_loads(channel)`.
   The engine keeps the channel under any document.
   Its task keeps no snapshot where the document reads no load report and no named signal, and none of its policies keeps a report.

6. **It puts a later document in force on the running engine**: `engine.apply(spec)`, refused where the document's generation is not above the standing one.
   The next decision runs under it, and a decision under way ends under the one it began under.
   The session table and the record of sent prompts stand, and so do the policies of a profile whose name and text did not change, under the rules of section 5.1.
   The policies built new are told the workers that stand before the call returns.

A caller that builds its engine with `InProcess::new(spec)`, as the crate's own cases and bench do over lists made by hand, makes each hand-over itself:

- `engine.set_registry(registry)`.
  With no registry the caller says `engine.forget(address)` when a worker is removed and `engine.joined(address)` when one joins.
  It says a removal and a registration at one address in that order.

- `engine.affinity().set_indexes(indexes)`.

- `engine.set_loads(channel)`.

- It spawns `engine.run()`.

A host makes none of these calls but `engine.set_loads`, where it builds another load monitor.

The table says what the engine's task tells the policies at each event of the registry.
The task names a worker by the id the host states of it (`Members::facts_of`), which is the id the host's lists name it by.
A worker whose host states none is named by the fingerprint of its address.

| The registry's event | The policies are told |
|---|---|
| `Registered` | a join |
| `Removed` | a leave, under the id told at the worker's join |
| `Replaced` | nothing where the host states the same id of the new object and that object serves every model of the old one; the models it left where it serves one of them no more; a leave of the old id and a join of the new one where the host states another id; nothing of an object the task does not hold |
| `StatusChanged` | nothing: a decision reads a worker's status on its object |

Three cases need more words:

- **Two workers at one address.**
  A worker removed and another registered at its address come as a `Removed` and a `Registered`: a leave and then a join.
  Where the registration is heard first, the worker is read as its id's next life: a leave and a join of the id, and the removal then tells nothing.
  That holds under the registry's own id of a worker too: a removal tells a leave only of the worker the task holds.

- **A reader that falls behind.**
  The events are a broadcast that drops its oldest for a reader that falls behind.
  The task then reads the registry whole, tells what changed, and last tells the ids that stand.
  So a stage keeps nothing of a worker whose whole life the channel dropped.
  The task does the same behind a channel that closed.

- **A host that states ids.**
  The task reads the registry whole in the same way at its next upkeep behind every registration, replacement and removal of a host known to state ids, from the first ask it answers with one.
  Such a host may have stated an id of a worker and taken it back ahead of the event.

The session table is told nothing: a pin on a worker that is gone stands until the session's idle time or two other workers end it.

For each request a host implements a small trait and calls the engine.
A controller does so for each frame it decides.
The gateway makes the one call of section 8.2, and the crate implements the trait for that call.
A host writes `model` and `make`; every other method has a default body.
A host of `InProcess` lends its worker lists by a second trait, `LendsLists`, whose one method lends none by default:

```rust
// engine/decision_engine.rs
pub trait RequestMaker {
    fn model(&self) -> &str;                          // the request's model
    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>; // builds the request
    fn shadow_ring<'w>(&'w self, spec: &'w AppliedSpec, shadow: u16) -> Option<(&'w dyn LentRing, &'w [u64])>; // the ring it lends its binding's shadow profile and its places on it, by that profile's word
    fn plain(&self) -> Option<Plain>;                 // what a plain request states, if it is plain
    fn states_session_key(&self, spec: &AppliedSpec) -> bool; // whether it states a value for its sessions rule's key, asked ahead of its making; `true` from a maker that does not say
    fn states_client_key(&self, spec: &AppliedSpec) -> bool; // whether it states a client's value, which a hash ring places it by where it states no session's key; `true` from a maker that does not say
    fn prompt_chars(&self) -> u32;                    // the length of its text in characters, asked for a plain request's lease
    fn prompt_bytes(&self) -> u32;                    // the same length in bytes
    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8]; // the request's id, asked under a document that keeps a sample, for a plain request one pick decided
    fn explain_id(&self) -> &[u8];                    // its host's name for a request that states no id of its own: a kept decision is found by it
    fn session_counted_under(&self) -> SessionCountedUnder; // where a worker object counts its session key's requests
    fn loads(&self) -> Option<&Arc<LoadSnapshot>>;    // a request's snapshot of the host's own; without one the engine reads its own
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>>; // the prompt's entry in the host's token tree or placement map, where the host lends one
    fn text_key(&self) -> Option<TextKey<'_>>;        // the entry of a prompt the host holds as text in its string tree, where the host lends one
    fn sends_to(&self, target: &Target) -> bool;      // whether its caller sends to this target of a pick: the prompt is stored for the first such
    fn sends_to_encoder(&self, position: u32) -> bool; // whether its caller sends to this encoder of an encode request's pick: the prompt is stored for no target behind one it does not
}

// engine/in_process.rs
pub trait LendsLists: RequestMaker {
    fn workers(&self) -> WorkerLists<'_>;             // the worker list, a pair's two lists, or an encode request's three
}

pub enum WorkerLists<'a> {
    None,
    Single(LentList<'a>),    // one list, for a single request or one that stands alone, lent with its cell
    Pair(PairLists<'a>),     // a pair's prefill list and decode list
    Encode(EncodeLists<'a>), // an encode request's three lists: its pair's two and its encoders
}

// engine/decision_engine.rs
pub enum Decided {
    Alone(AlonePick),           // a position in the list; nothing is owed to the engine afterwards
    Whole(DecideOutcome, bool), // a full decision with its lease
}
```

A host that calls the engine through this trait alone has more to do itself.
Among its duties:

- derive the routing key by the document's rule and hash the prompt into blocks, inside `make`;

- try the targets in order, checking each worker's health again;

- keep the decision's lease and report each event;

- turn a refusal into a status.

That is too much.
The gateway's earlier integration needed a module of its own of 19 files and 13,856 lines (tests included) for it, and a branch in every route.
For a single request, a pair and an encode request, `place` of section 8.2 now derives the key, hashes the prompt where a decision reads its hashes, and tries the targets, and its `Placement` keeps the lease.
The host still says the two events and turns a refusal into a status.

**A lent hash ring.**
A host that keeps a hash ring of a model's workers can lend it with a request.
The request's facts carry the ring, behind one trait (`LentRing`), and where the request stands on it (`RequestFacts::ring`, `RequestFacts::ring_positions`).

There is a trap for the lender: classic asks its ring for two different texts.

| Policy | What classic asks its ring for |
|---|---|
| `prefix_hash` | the sixteen hex digits of the hash of the bytes a request is placed by, also where those bytes are a routing key's (`ring_key` and `find_worker_with_load_balance` in `model_gateway/src/policies/prefix_hash.rs`) |
| `consistent_hashing` | the routing key's own text (`find_by_consistent_hash` in `model_gateway/src/policies/consistent_hashing.rs`) |

A lender that states a request's place from the wrong text sends routing keys to other workers than classic does, and no test in the crate sees it.

The trait keeps the two questions apart: `position` answers for a key's own text, `head_position` for a head of the request, each by the lender's own recipe.

A caller of the one call states the ring alone (`PlaceRequest::ring`).
The engine reads where the routing value stands on it with the request's keys, under a profile whose ring stage places a value by its own text.
Under `prefix_hash` the engine cuts the request into the heads classic cuts it into and asks the ring where each stands (`LentRing::head_position`): the routing value where a header handed the request one, else the prompt's heads.
Where a document names the request's own id as a source, the value it hands is no head: it names the session alone, as classic hashes a header's key and never the id's.
A ring whose lender places no head answers nothing: such a request is lent no ring, the lender is asked about no further head, and the stage's own ring places the request.
A request that has no head states no place and is lent no ring either.
The stage's own ring keys a request by its block hashes.
A request that states a place on the lent ring is keyed by none, so the one call hashes no block of it: a single request, under a document where no other stage reads the hashes or what the workers hold of a request, and no binding names a shadow.
A pair under such a document carries no block either, where each of its sides states a place.
A side that states none is keyed by its blocks on its stage's own ring, so that pair is hashed.
The items of an encode request are placed on that one ring too, each by its own text, where the encode profile's ring stage reads it.

Under a document no stage of which declares a request's hashes, and none of which reads what the workers hold of it, the one call makes no value of them.
It writes the prompt's sizes into the request's facts and looks up no model's block size: such a request states a block size of `0`, which reads the view's.

A pair is lent the one ring for its two lists, and where its two sides read it by one word, one list of places is both sides'.
Where they read it by two forms, or cut a prompt at two depths, each side is stated what a single request of its own profile is stated: the request's facts carry the decode side's list beside the prefill side's (`RequestFacts::decode_ring_positions`), and each side's stage walks the lent ring from its own places, as each classic policy walks the model's ring from its own.
A side whose own profile reads the ring by two words is stated nothing, as a single request of that profile is, and its stage places by its own ring.

**One ring under a controller.**
A controller has no ring of a host's to be lent, so it lays that ring itself.
The wire contract spells the recipe, with answers a build can check itself against (`RequestFacts.ring_positions` in `policy_plugin.proto`).
A worker takes 150 points, each at the BLAKE3 position of the worker's registration key, a `#` and the point's number.
A gateway's frame states where its request's routing value stands on its own ring.
The controller walks its lay of that ring from there, over the workers of the request's model.
So a routing key keeps one worker in a gateway's own process and under its controller.
Under a plain ring's profile the frame states that one place.
Under `prefix_hash` it states where the prompt's heads stand, the deepest head's first and 64 at the most, or the one place of its routing key.
The controller reads the list under a profile of its own document that reads the ring by one word, and walks its lay from the first place.
Under a bounded-load rule it tries the places in their order.
So a prompt under `prefix_hash` keeps one worker in a gateway's own process and under its controller too.
A pair's frame states the one list for its two sides, and a decode asked again states it again.
A pair whose two sides read the ring by two words is stated two lists, and those cross in no frame.
A gateway and a controller that read two generations of a spec may hold two words for one request: the controller then reads the first place by its own.
A request that names its profile is decided under that profile's document, and its frame states the list of that document's word.
A request whose own binding places a routing value by its own text is the one exception: its frame then states that place alone, as a gateway of an older build does.
The controller's own ring places a prompt that is named to `prefix_hash` there.
The items of an encode request follow the same ring.
A key that carries its text is placed by that text on the controller's lay of the ring, where the encode profile is the plain ring.
A key stated as a hash states no place, and the encode stage's own ring places it.
The ring is a generation's: its first decision that reads the ring lays it, 150 hashes a worker.

### 8.2 The contract as designed **[partly]**

Everything in the list above that is the same for every host moves into the crate.
A host does three things.
The names below may change; the contract may not.

**1. At start, hand over what it already has, once.**

```rust
// engine/in_process/start.rs
let data = WorkerData::of(
    registry,                              // the worker registry: the engine's task follows its events
    Some(load_monitor.subscribe()),        // the load monitor's channel
    Some(kv_monitor),                      // the host's indexes of cache events
);
let (engine, task) = InProcess::start(spec, data);
engine.set_lists(lists);                   // the worker lists by model: the task fills their cells
runtime.spawn(task);                       // the engine's own background task
```

The engine lives as long as the process, so a placement holds a plain reference to it.

The start answers the task, and the host spawns it on a runtime of its choice: the start spawns nothing.
The call is marked `#[must_use]`, with the reason that the task does nothing until it is spawned.
So the compiler warns a caller that drops the whole answer.
It does not warn a caller that keeps the engine and drops the task.
That caller's engine keeps no load snapshot, runs no upkeep, tells no policy a load report and fills no cell ahead of a request.
By itself it tells the policies no worker either, with one exception: a later document put in force has the policies it builds new told the workers that stand (section 8.1, step 6).

The start takes no worker lists.
Each request gives its own.
The engine's task asks only the lists a host hands it beside the start, to fill their cells (the fifth job below).

The engine's background task does what a host did by hand.
Five of its jobs are built (`InProcess::run`):

1. the upkeep, once a second;

2. the newest load snapshot kept at hand, swapped when the monitor publishes one, so that a decision reads it without touching the channel;

3. a worker that joined or was removed told to the policies, read from the events of the registry the host hands at the start (section 8.1);

4. each new load report told to a policy that keeps a number of it;

5. a model's cells filled ahead of its requests, for a host that handed its lists.

A host that builds another load monitor hands its channel again (`engine.set_loads`): a channel ends with its monitor.

The task's first upkeep runs at its first poll, where it reads the registry and takes the load channel.
So a host relies on both once the task has been polled once, not when the start returns.

The fourth job serves a policy that keeps a number of each worker's load report (`Lifecycle::keeps_loads`).
No stock policy keeps one: the job serves a policy a host registers.
At each load snapshot the task takes, it tells such a policy the reports that are new in it, for the workers it follows in the host's registry, and only then keeps the snapshot at hand.
A report is new where its sample instant is not the one the task told last of its worker.
The channel keeps one snapshot, so of two reports of one worker the task took no snapshot between, the earlier is told to no policy.
A told report states its named values too, one cell a signal the document declares and in the document's order.
It states them under a document in which a stage that keeps reports keeps a signal's column.
That stage reads its column's cell (`SignalColumn::told`) for the time of the call and copies out what it keeps.
A report that is not the whole of its worker object states none, as a list's cells hold none of it, and neither plugin view carries the values yet.

The fifth job fills a model's cells ahead of its requests, for a host that handed its lists (`InProcess::set_lists`).
The task asks the host for lists (`ModelLists::lists_of`):

- behind a word of a registration, a replacement or a removal, for the lists of each model the word's worker serves;

- behind a whole read of the registry, for the lists of each model a standing worker serves.

It asks each handed list's value, which fills a cell that holds none, so the list's first request reads a filled cell.
Words that stand ready together are heard first, and each model is asked once behind the last of them.
The upkeep asks what is owed at that minute too, with words still standing.
Lists handed behind the task's first poll are owed at its next upkeep, every list that stands once.

The task asks at those moments alone, and it fills the lists that stand at its ask.
So six kinds of list are filled ahead only where a later ask of their model finds them, and by their first request otherwise:

- one a request asks ahead of the task;

- one published again ahead of the task's ask;

- one the registry publishes with no event (the worker crate's registry does so where a worker's model cards are refreshed);

- one of a model its word's worker no longer states;

- one lent under no model a worker serves;

- one the host builds behind the task's ask.

These faults are held and counted with the task's faults (`InProcess::upkeep_faults`):

- a panic of the host's own code where a worker names its models, which costs that worker's fills and, where the worker was replaced under its id, its record of sent prefixes and the stages' word of the models it left;

- a list refused for its facts, which costs its own fill alone;

- a panic of the host's own code where it hands a model's lists, which costs the lists of that model not yet handed.

The policies are told the word all the same.

The host keeps one empty cell beside each worker list it publishes.
That is one field in the host's `Generation` type.
The engine fills the cell at the list's first ask: the task's where the host handed its lists (the fifth job above), and the first decision's otherwise.

The cell is built.
A request's `WorkerLists` name each list as a `LentList`, and the decision that needs a list asks its cell.
The start does not take the lists' trait yet.
A host hands its lists by `InProcess::set_lists`, and the field of the start's data comes with the change in which the gateway hands its own lists.

**2. For each request, one call.**

```rust
// engine/in_process/request.rs, place.rs and unplaced.rs, behind the feature `in-process`: built for a single request, a pair and an encode request
pub struct PlaceRequest<'a> {
    pub model: &'a str,
    pub lists: WorkerLists<'a>,       // one list, a pair's two lists with their pair classes, or an encode request's three
    pub prompt: Prompt<'a>,           // token ids or text, and the seeds of its cache partition
    pub headers: &'a dyn HeaderRead,  // the engine reads the headers the document names
    pub request_id: Option<&'a str>,
    pub explain_id: Option<&'a str>,  // its host's name for it: what a kept decision is found by where it states no id
    pub explain_id_header: Option<&'a str>,  // the header that holds that name: read under a document that keeps a sample
    pub issued_session: Option<&'a IssuedSession<'a>>, // what a host that issues session ids lends: asked for an id where the binding issues one
    pub tenant: Option<&'a str>,
    pub tenant_hash: u64,             // the tenant's fingerprint, from a host that hands no text of it: zero states none
    pub priority: i32,
    pub streaming: bool,
    pub max_output_tokens: u32,
    pub body_tokens: u32,             // the size of the request's whole body: an admission's limit of tokens charges it
    pub media: MediaCounts,
    pub demands: Demands,             // what the request needs of its worker
    pub encode: Option<EncodeItems<'a>>, // the items of an encode request
    pub attempt: u8,
    pub tried: &'a [WorkerId],        // workers earlier attempts used
    pub budget_micros: u32,           // time left for the decision
    pub asked_again: bool,            // the host asks the request again at one attempt: no limit is charged and no admission judges it
    pub decode_again: bool,           // the caller asks a pair's decode again behind its prefill
    pub counted_on_decode: bool,      // the caller counts the request on its first decode at that ask
    pub ring: Option<&'a dyn LentRing>, // the hash ring the caller keeps of the model's workers
    pub admits: Option<WorkerRule<'a>>, // the route's own rule, asked of the pick
    pub admits_kept: Option<&'a RuleCell>, // a cell lent beside that rule: the places it takes of a pair's two lists
    pub ticket: Option<Ticket>,       // the ticket the request waited on, where an admission held it and its turn came
}

pub type WorkerRule<'a> = &'a dyn Fn(&dyn Worker) -> bool;

impl InProcess {
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced>;
}

pub struct Placement<'a> {               // built, see part 3
    pub worker: Arc<dyn Worker>,         // where the request goes
    pub decode: Option<Arc<dyn Worker>>, // a pair's decode worker
    pub encoders: Encoders,              // an encode request's encoders, one a placed key: one pointer wide
    pub routing_key: Option<&'a str>,    // the key the document derived, for the in-flight counters
    pub profile: &'static str,           // the label of the profile that picked, for the host's own counts
    pub decode_profile: Option<&'static str>, // a pair's decode side's profile, by its label
    pub overlap: Overlap,                // how much of the request the worker it goes to holds, of how much: leading blocks, or a lent tree's tokens or UTF-8 bytes
    // private: the lease, where the pick has one (section 6): an encode request's always
}

pub enum Unplaced {
    Shed { reason: ShedReason, emptied_by: &'static str, retry_after_secs: u16, side: Option<PairSide> },
    Queued,
    Held(Ticket), // an admission of this engine or of its controller holds the request: the host awaits the ticket's turn
    PrefillsFull, // the host's admission holds back every prefill of a pair that has an open partner: the host waits for room
    NoWorkers,
    Refused(DecisionRefused),
}

impl Unplaced {
    pub fn refusal(&self) -> Option<Refusal>;   // built: the typed word of a limit's, a full hold's or a closed step's refusal
    pub fn declined(&self) -> Option<Declined>; // built: a decline by name, read once for a host; `None` for a shed the typed word of a refusal reads
}

pub enum Declined {
    Unbound,          // the spec in force binds no plan of the request's kind for its model: no retry changes it
    Profile,          // the request names a profile its binding cannot take: the request's own fault
    By(&'static str), // any other decline: the name the engine declined the request under
}
```

Inside `place` the crate derives the routing key, hashes the prompt where a decision reads its hashes, decides, and tries the targets best first: health and circuit breaker are read again, and the route's rule is asked of the picked worker.
If none holds, it decides again over what is left.
The host sees a worker or a reason.

The crate reads a request's headers by the names the document writes: its key sources, the header a request names its worker by, and its view's list.
Each name is parsed once, where the document is applied, and the request's reader is asked by the parsed name (`HeaderRead::header_by`).
An HTTP server's map of headers answers by it and parses no name at a request.
A reader that provides `header` alone is asked by the name's text, as the document writes it.
The header a routing key came from is read once a request: where the view lists it, the key's own text states that header to a stage.
Where a lineage suffix left the key, the header is read for the view.

Built so far, for a single request, a pair over its two lists and an encode request over its three: the key, the hashes, the decision, and its targets tried best first by health, circuit breaker and the route's rule.
Where none holds, a lease the pick was issued is given up at once and the decision is made again, told to leave out the workers that could not be sent to, three decisions a call at most, and one more behind a first decision of the call's own first ask that named fewer than four workers: its ring's first, those a rank left in front, or every worker a list of fewer than four has; then the request has no worker (`NoWorkers`).
A single request's first decision may name fewer than four targets, down to one (section 5.6, step 9).

A pair's target holds where both its workers can be sent to.

A profile's `not-tried` filter leaves those workers out while another worker remains, and a profile that lists no such filter decides over the whole list again, or over the workers the rule takes once a call is held to them.
Of a pair's target they are the sides that could not be sent to: a side that held stays a candidate.
A worker the rule refuses is left out like one that is not ready.

Behind the first decision of a single request or of a pair none of whose targets holds, whether the rule refused them or they were not ready, a rule the request states is asked of every worker of the list once, ready or not, and the later decisions are held to the workers it takes.
A single request that was held ahead of its first decision (a picker that takes turns, section 5.6) keeps those workers, and its rule is not asked of the list a second time.
Under the crate's own `passthrough` a single request whose pick the rule refused takes no later decision where the rule takes an eligible worker behind the pick: the rule is asked on of the list in its order, and that worker is the request's place (section 5.6).
Where the rule takes none there, its answers are the hold, and the call decides again as above.
A pair's rule is asked of each of its two lists, among the places its host states for that side, and its later decisions are held to the workers it takes on each.

A pair's first decision that sheds the request as saturated has the rule asked the same way.
It judged the overload over the whole lists, and the next decision judges it over the workers the rule takes.
So has a pair's first decision that sheds the request with no endpoint for a side of the pair.

So has one that says the wait for room on the prefill side, for a pair that names no worker.
So has one for a pair that names its decode alone where no prefill the rule takes opens the pair: its number is not read.
The next decision says the wait again where the rule's prefills stand at their limit.
An encode request's first decision has the rule asked in each of those cases too, where it answers for its pair, with an item and with none.

A pair or an encode request that was held ahead of its first decision to the workers its rule takes of both lists (a picker that takes turns, section 5.6) keeps that decision's shed and its wait.
The decision judged the rule's workers alone, so the rule is asked no second time and no decision more is made.

Workers that stand in the whole lists and that the rule refuses keep the pair's default from the workers the rule takes.
Among those alone the default crosses a liveness doubt.

Where no prefill of the lists pairs with a decode, such a shed answers the call as it is, with its stage and its side.
The rule is not asked behind it: no rule changes that.
The gateway's own selection answers a list with no worker, and lists where nothing pairs, whatever its filter takes (`pair_pass` in `model_gateway/src/routers/common/placement.rs`: its tests of the lists whole).

A request that states a hard demand keeps its first shed with no endpoint the same way, with its stage and its side.
Its decision was handed a part of each list, the workers that meet the demand.
The rule is asked behind such a request's shed as saturated alone.

So the rule's one worker of a long list is found, one over its overload thresholds is answered by the binding's rule for a list wholly over them, and one an earlier attempt tried is handed again where no other is left.
A request whose rule takes no worker of a list is shed with no endpoint under `admits`, but for four cases of a pair and of an encode request's pair.
A pair held to its named prefill alone is shed under `target-worker` there instead, on that list's side, as said below.

The first of the four stands behind a first decision that shed the request with no endpoint.
That shed is the answer, under the stage that decision names and with no side, but where the fourth case answers in its place.
That decision judged the lists it was handed, as the gateway's own selection judges every worker of a list on its wire where its filter takes none of them.
The rule's lists are the caller's to judge a role by.

The second and the third stand behind a first decision that shed the request as saturated and said the list it shed over.
They hold for a request that states no hard demand and whose host states no places of the prefills or the decodes.
They hold under a binding that sheds a list wholly over its thresholds, and in both that shed is the answer.

A prefill that pairs with no decode is no prefill of the rule's in either: the gateway's own selection holds no such prefill.
So a rule that takes only such prefills is answered as one that takes none, by the one test the call holds of the rule's prefills.
In the second the rule takes no prefill, and the decision shed over the prefills: the decodes are then not asked.

In the third the rule takes a prefill and no decode, and the decision said a list.
There the shed is the answer where one of the rule's prefills can take the request and the decision shed over the decodes, and where none can, one of them is ready and every ready one is over its thresholds.

A shed that stands names the side of the list the gateway's own selection judges there.
That is the decision's own side, but the prefill side where none of the rule's prefills can take the request, whichever list the decision said.

The fourth case stands where the rule takes a prefill and no decode, and no shed as saturated stands.
So it is behind a first decision that picked, shed the request with no endpoint or said the wait.
It is also behind a shed as saturated that does not stand.
The request states no hard demand, and its host states no places of the prefills or the decodes.
One decision more is then held to the rule's prefills, with no decode lent.

Under a binding that sheds a list wholly over its thresholds, that decision may shed the request as saturated: that shed is the answer, for the prefill side.
It does where the rule's prefills that pair with a decode are so and none of them stands under the prefill side's hard filters, its limit set aside.
Under a side that lists no overload veto, one over its thresholds may stand, and the answer stays as it was.

Any other shed of that decision leaves the answer as it was.
So does a shed as saturated that an encode request's decision makes over its encoders, which it judges first.
A decision that panics there is answered as refused, as any is.
The gateway's own selection judges the rule's prefills first there (`pair_pass` in `model_gateway/src/routers/common/placement.rs`, where no prefill is eligible).

A pair's decision asks one question where its prefill side sheds, with no pair for its default and no prefill that waits on its admission limit alone.
The question is the gateway's own selection's: is the one list that selection judges wholly over its thresholds?
The list is every decode at the request's places, where a prefill at those places that pairs with a decode of the pool stands as it is, its limit aside.
A decode that pairs with no prefill is of that list too.
Else the list is those prefills.

Under a binding that sheds a list wholly over its thresholds the decision sheds the request as saturated exactly where that list is so, and says the list.
Under a binding that steers no such shed is saturated.
The count holds every worker that is ready with a closed breaker, one under a liveness doubt too.
Such a worker under its thresholds keeps its list from being wholly over them.
The count asks each row the health stage's own test, with no doubt on the row, and a row that passes it the overload veto's own test.

A picker that declines keeps its own reason.
Every other shed there has no endpoint, under the stage that left a pass nobody.
Where that stage is the overload veto, whose name is the word for saturation, one rule names the shed.
The shed takes the name of the stage that refused a worker with room of the list judged.
That is `healthy` for a worker under a liveness doubt, and `partnered` for one that stands and pairs with nobody that stands.

Where two stages each refused such a worker, the first of them in the profile's order of filters names the shed.
Where no worker of the list has room, the first worker the count names is asked the same way, and a list that holds no worker names `partnered`.

The question is asked over whole lists alone.
A request's hard demand hands the decision a part of each list, the workers that meet it.
Behind it the decision asks no question.
Its shed keeps the name of the stage that left a pass nobody, the overload veto's too.

An encode request's pass hands the decision no part.
It runs for a request that states an item, or holds its decode to the ones that take images.
The workers it admits are each side's places: for an item the prefills an open encoder serves, and for such a decode the ones that take images.
The lists stay whole, and the decision asks its question as for a pair whose host states those places.
Section 8.2 says where that parts from the gateway's own selection.

Behind a part the decision says its list as it did before the question stood, where the overload veto ended the pass.
That is the decode list whole beside a prefill that stands, and else the prefills that pair, each where wholly over its thresholds.
The count is read there for that word alone, and names no shed.

Over whole lists and behind a part alike, a shed under the prefill side's admission limit says a wait for room.
A picker's decline aside, where the side's own run sheds the request, the decision names that limit for a prefill with an open partner that stands but for its limit.
It names it too where the pair's default takes a prefill at its limit, under a profile that lists the limit as a hard filter.

A rule the request states is asked before the call waits.
A pair that names a worker has it asked at its count, ahead of its first decision.
An encode request is asked as its pair is, with an item and with none.

Behind the pair's default and its question of saturation, where no prefill at the request's places stands but for its limit, the limit names no shed.
The prefill side's stage is read there with the limit set aside.
So the limit's place among the prefill side's filters changes no answer there, under filters whose word on a row does not turn on how often they are asked.

Under this rule the limit is set aside on the prefill side alone.
A decode side that lists the limit reads it in its own profile's order, where the pass over the partners names the shed.
That pass can end at the limit.

The places a host states for the prefills or the decodes hand the decision the workers at them, and it counts those.
So do the places of an encode request's pass: the prefills an open encoder serves for an item, and the decodes that take images for a decode held to them.
Places are judged as stated, with no fallback to the list whole.
A host that wants the gateway's own selection's filter, with its fallback, states it as the route's rule.

For a request whose host states such places the call acts on no word of the prefills or the decodes.
A shed made over the encoders stands for it as for any, ahead of that test.

Places of the encoders alone hold an encode request to no part of its pair's two lists, and nor does its encode pass.
Where the pass leaves a prefill or a decode out, the call acts on the decision's word of a list all the same.
The gateway's own selection judges the workers its filter takes there.
Where that filter takes none of a list it judges the list whole, which the call does not.

The gateway's own pair selection answers its overload shed in both cases, and over the lists as the decision counted them the shed stands in no case where that selection answers that it has no worker.
It judges one list: the prefills where no prefill the rule takes can take the request, and else the decodes.
It judges that list over the rule's workers of it, and whole where the rule takes none of it (`pair_pass` and `admitted_pool` in `model_gateway/src/routers/common/placement.rs`).

It reads a list's overload over the workers that are ready with a closed breaker, one under a liveness doubt too (`all_overloaded` in `model_gateway/src/routers/common/overload.rs`).
It holds no prefill that pairs with no decode (`PdPairIndex::build` in `model_gateway/src/routers/common/pair_index.rs`).
That selection sheds for overload under its shed option alone (`failure_from` in `model_gateway/src/routers/common/placement.rs`).
It narrows its lists by the route's filter ahead of every judgment of a worker (the `admitted` test of `pair_pass` there).

A call's later decision is given what the call has left of the request's budget, and a request with none left when a decision is due is shed under `budget`.
Where a call holds its request to its rule's workers ahead of the first decision, the budget is counted from that hold, and the first decision is given what is left.
A pair's call and an encode request's count as a single request's does: one budget a call.
A pair's shed under `budget` names no side.

Where one decision more is held to the rule's prefills alone and no budget is left, it is not made: the call answers the rule's own shed.
A call's first decision may say the wait for a prefill's room.
Where none of its budget is left once its rule was asked, the call does not wait: it is shed under `budget` too.

One answer of a pair stands open there under rule 6.
In it the engine's answer is of another kind than the gateway's own selection's: a shed as saturated beside anything but its overload shed, or a shed with no endpoint beside anything but its answer that it has no worker.

- A part of a list.
  A request's hard demand hands the pair's decision the workers that meet the demand.
  The places its host states for the prefills or the decodes hand it the workers at them.

  Behind a hard demand the decision asks no question.
  The call acts on no word of the prefills or the decodes for a request whose host states places of them, a word of a list that stayed whole too.
  An encode request's pass makes no part: the workers it admits are places of its pair's decision, and the call acts on that decision's word of a list.

  Where the rule takes no worker of a list the engine sheds a request held to a part with no endpoint.
  It does so under `admits` behind a first decision that picked or that shed it as saturated, as it did before a shed stood behind a rule.
  No decision more is held to the rule's prefills for such a request.
  So where no shed as saturated stands, one whose rule takes prefills wholly over their thresholds and no decode keeps that shed.
  The gateway's own selection answers its overload shed under a filter that takes those workers.

  Behind a first shed with no endpoint, a request whose host states places is shed under that shed's own stage.
  One that states a hard demand keeps that shed with its side, whatever the rule takes.
  Where the rule takes only workers of a list that the demand left out, the decision held to them gives the demand's refusal for that list's side.

  The gateway's own selection states no places: it holds such a need in its filter and its wire.
  It judges the workers on the request's wire that its filter takes, and the wire's workers where its filter takes none.
  Where no worker of a list is on the wire it judges every worker of that list, with no filter (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
  It sheds for overload where those are wholly over their thresholds.

  Behind a hard demand the decision's own shed parts from that judgment too.
  No count of the workers it is handed names its shed: the shed is saturated where the overload veto left a pass nobody, and else has no endpoint.
  That selection counts the list above, a wider one where no worker is on the wire.
  The two differ in kind where the stage's name and the count read otherwise.

  An encode request's pass ended its part.
  Its pair's decision is handed both lists whole and asks its question.
  The gateway's own selection judges such a request under its encode filter.
  That filter takes the workers an encoder it may use is fit for and, for an image need, the decodes that take images (`encode_selection_over` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
  The pass admits the prefills an open encoder serves, for an item, and the decodes that take images, for a decode held to them.

  A probe of 415,800 states of a request with one item reads that selection's kind and its side in each, under a binding that sheds and under one that steers.
  So does a probe of 46,200 states of an item that needs a decode that takes images.
  Both probes hold one runtime, open encoders alone and no rule.

  Outside them two shapes stand open.
  In the first a decode is of a runtime that no encoder that selection may use is of.
  Its filter leaves that decode out, and it judges the decodes left.
  The lists the engine is handed say one state for the two fleets, so it judges that decode too.
  The kind of a shed can differ, and a request that selection places across a liveness doubt is placed nobody.

  A host that states that filter as its route's rule leaves the decode out of the engine's judgment too.
  The gateway's encode stage states it where the engine placed nobody under the route's three rules (section 9.2).
  A case of that stage holds a fleet of two runtimes.
  For a host that states no such rule the shape stays open.

  In the second the one prefill an open encoder serves pairs with no decode.
  The prefill that pairs hands to an encoder that is registered and not open.
  Where both are over their thresholds under a binding that sheds, the engine sheds with no endpoint under `partnered`, for the prefill side.
  That selection answers its overload shed there, for the prefill's role (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`): read from its lines, not run.

  One refusal made behind a demand's cut differs too, where no prefill pairs with any decode.

  It is a request whose hard demand no prefill meets, over lists that both hold a worker.
  It is given the demand's refusal ahead of the pair's decision: no endpoint under the demand's stage, for the prefill side.

  The gateway's own selection tests its pools whole first there and refuses for the decode's role, with no compatible pair or no decode (`pair_pass` in `model_gateway/src/routers/common/placement.rs`).
  It holds a demand in its filter and its wire (`with_pd_pair_inputs` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).

  An encode request none of whose open encoders serves a prefill is refused there as that selection refuses.
  Where the pass makes no refusal of its own, the pairing is asked of the lists whole ahead of the pass's places, and the shed names the decode side.

  A hard demand parts the two further where no pair stands among the workers it leaves and one stands among those it left out.
  The engine refuses over what the demand left: the demand's refusal for a list it left nobody, and else the decision's own shed, saturated or with no endpoint.

  Over gRPC, where no prefill is on the request's wire, the gateway's own selection judges the prefills that pair, all of them and with no filter (`admitted_pool` in `model_gateway/src/routers/common/placement.rs`).
  It refuses for the prefill's role, by its overload shed where they are wholly over their thresholds.
  So the kind differs where one of the two sheds for overload and the other does not, and the side where the engine named the decodes.

  Each is a defect with its cure owed.
  The answer ends where the call holds the rule's workers to the part and reads the word of a list that was whole or that a demand alone cut.
  The shed behind a hard demand ends where the decision judges the list that selection judges there.
  An encode request's two shapes end where the engine is told which workers that selection's encode filter leaves out.

  The refusal ends where the pairing of the lists whole is asked ahead of the demand's cut.
  The last ends where the engine judges the prefills a demand left out as that selection does.

**[built]** A single request can name its worker.

- **Where it is named.**
  A binding's `routing_key` block names a target source (`KeySourceSpec::target`): a header whose number names the one worker the request goes to.
  The preset of `consistent_hashing` names `x-smg-target-worker` as that source, as classic's policy of that name reads it, and the routing settings write the same source for that policy alone.

- **How the number counts.**
  The one call reads the header once, ahead of its decision.
  The number counts, from 0 and in the list's order, the workers that are available by the worker's own test and that the route's rule takes, as classic counts them (`select_pass` in `model_gateway/src/routers/common/placement.rs`; `target_among` in `model_gateway/src/policies/consistent_hashing.rs`).
  A worker that fails a hard demand of the request takes no number: classic counts over the pool it narrowed to a pinned request's wire (`Candidates::of` in `placement.rs`).

- **What the call does with it.**
  The call's one decision is held to the place of the worker the number reaches (`Constraints::places`), and the request goes to that worker or to none.
  A retry is a new call and counts again by the same tests: a worker an earlier attempt tried takes a number where it passes them, and is handed again where the number reaches it.

- **When the request is shed.**
  Where some worker of the list can be sent to, the request is shed with no endpoint, under `target-worker`, in each of these cases: the text is no number, the number reaches no worker, or the worker it reaches cannot take the request after all.

- **What it costs under a document that names none.**
  Whether a binding names a target source is decided when the document is applied: a request under a document that names none pays one test of that word, and no header of it is read for a target.

Where no worker of the list can be sent to, there is none to count.
Classic answers such a request by its default for workers that are all vetoed, as it answers any request, and lifts no veto for its routing value (`overload_fallback` in `placement.rs`; `routes_by_session_key` in `consistent_hashing.rs`).
The engine places it as a request that names no worker and carries no routing value, by the binding's rule for workers that are all vetoed.

**[built]** A pair can name its worker too, a side at a time.
Classic reads the header once a side, each side's policy over its own workers (`pair_pass` in `placement.rs`), and a side it holds is narrowed by no admission filter and by no retry (`strict_target`, `admission_prefilters`).
A pair's binding names one list of sources for its two sides, so the target source is the side's whose profile is the hash ring keyed by no prefix (`Engine::names_worker_on`): classic's policy of that name alone reads the header.

The call counts the prefill's number as classic counts its candidates: the prefills that can be sent to and have a partner that can, at the places the caller states for each side, and those with such a partner among their first partners alone where there is one.
A worker that fails a hard demand its side's role is held to takes no number on that side: classic narrows both pools of a pinned pair to its wire ahead of the count.
A place its host masks takes no number either, as one that fails its own test.
The mask (`PairLists::prefill_stalled`, `PairLists::decode_stalled`) states a veto the host's worker objects do not carry, and classic's carry every veto its count reads.

Where the decode's side is the ring's too, its number counts those partners of the prefill reached, and the pair's one decision is held to the two places (`PairLists::prefill_places`, `PairLists::decode_places`).
Where it is not, the decision is held to the prefill's place and the decode is its own profile's pick.

A named prefill at the admission limit is waited for (`Unplaced::PrefillsFull`) where the count reached its pair and the decision held to it says the wait.
Classic's selection tests the capacity of its prefill pick too, ahead of its decode.
A named decode with no free room is taken, because the `has-room` filter is soft (classic, `retain_decodes_with_a_room`).
A retry is handed the pair again.
A number that reaches no worker on a side sheds the pair under `target-worker` and names that side, as classic refuses for the role whose policy found no target.

A named pair that cannot be sent to after all is shed under `target-worker` too, and moves to no other worker.
Its side follows the order of classic's reads, the prefill's first.
The shed names the decode side where a pair of the call's last decision lost its decode alone.
It names the prefill side otherwise: a pair that lost both workers is no such pair.

Classic's hash policy reads the health of the worker at the named place once more at its pick.
One that is not healthy and eligible then is that policy's miss: the pair is declined for the prefill's role, and no decode is picked.
Behind the prefill's pick classic reads the pick's partners a second time.
It refuses for the decode's role where none is open, or where its number reaches none.

One such refusal follows the route's rule, for a pair held to its prefill alone.
Behind the call's first ask of it, where that sent to nobody, the route's rule is asked of the named prefill's place.
It is asked of the decodes where it takes that prefill.
It is asked so behind a first decision's shed that goes to the rule too.
A pair held on both sides is asked no second time, except its encode request behind an encoder alone that could not be sent to.

Where the rule takes no worker of a list, the call ends on the rule's refusal there, under `target-worker`, and names that list's side.
That is the prefill side where the rule refuses the named prefill, and the decode side where it takes that prefill and no decode.
No decode is asked behind a refused prefill, so a rule that refuses both names the prefill side.
It needs a rule that took the worker at the count and refuses it later in the same call.
An encode request that names its prefill is answered alike, with its item or without.

Classic asks such a rule at other reads than the engine's, and of every prefill it can pair.
So its answer there can differ: it can place the pair, or refuse for the other role.
Where the rule turns no more it can differ too: the engine's side is the rule's alone, and classic's role follows each worker's state and partners.

Behind a refused named prefill classic judges the prefills that are left.
It can place the pair on one of them, by its number or by its fallback over a veto.
Where one of them is open and none pairs with an open decode, it refuses for the decode's role, unless its fallback finds a pair.

Where no decode can be sent to, a decode over its thresholds alone counts as a partner, and the decode goes by load, as classic pairs such a pool.
Under a binding that sheds a pool over its thresholds on every worker, no decode counts so, as under classic's shedding.
Where no prefill is counted, the pair is placed as one that names no worker, and a pool its binding sheds is shed as for any pair.

A pair held to the two workers it names books its decode with its prefill under every document, as classic picks a decode once, with its prefill: a decode asked again behind the prefill is refused as one that never stood chosen (`DecodeRefused::NotChosen`).
Classic's side of every clause is `pair_pass`, and the cases name its lines (`place/tests/pair/named.rs`).

**[built]** Where the decode's side alone is the plain hash ring, the prefill is its own profile's pick, known inside a decision alone, and classic counts the decode's number behind that pick (`pair_pass`; its case `an_explicit_target_under_consistent_hashing_keeps_its_full_decode_partner` in `model_gateway/tests/unit/routers/common/placement/tests.rs`).

The call lends the places of the decodes that can be sent to, counted as a pair named on both sides counts them (a hard demand a decode is held to, a place its host masks), and states the number to each of its decisions (`Constraints::target_worker`).
A decision counts it among the partners at those places of the prefill it picks, its first partners where the pair is made among those, and its decode side keeps that one decode through every pass.
It books that decode with its prefill under every document, as a pair held on both sides does.
Under a binding that lists labels the decode side is cut to the decodes that carry them, and the number still counts the lent places: a decode it reaches outside the cut sheds the pair under `target-worker`.

A number that reaches no partner sheds the pair under `target-worker`, and so does a decode the decision cannot name: the partners of no other prefill are asked, as classic refuses there.
The pair's default for a pool its vetoes refuse reads no number, as classic's reads no header, and a decode pool all over its thresholds states none.

The call states none either where no prefill opens the pair: none that can be sent to, read as a pair named on both sides reads its prefills, has a partner among the decodes counted.
Classic reads no header there: it answers as for a pair that names no worker, and pairs by load a pool whose every worker is vetoed (`relaxed_pair`).
So does the engine, whose default pairs over the caller's own places.
A prefill over its thresholds alone opens the pair too where its profile weighs load itself and its binding steers, as classic lifts the veto for such a policy with its shedding off.

A decision that states a number beside no places of its decode side is declined under `target-worker`, and so is an encode request's that states one.
A controller's served decision is lent the same decodes and stated the number its pair's frame carries (section 10.1).

**[built]** An encode request can name its worker too: the number names its pair's workers, on each side that reads it, and no encoder.
Classic takes such a request's pair by its pair selection, and picks an item's encoder under headers that hold the item's content hash alone (`assign_encode_workers` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
A request that names no worker is placed as under any other document.
A target source its binding names costs it one lookup of that source's header.

A request the encode pass is not laid for is its pair's alone: it states no item and holds its decode to no images.
Where it names a worker, it is answered as a pair that names that worker is, by the pair's own rule.
The pair's entry answers it: that entry's refusals apply, and it is observed as a pair's request is.

For any other request, where its prefill's side reads the number, the call counts the pair as it counts a pair's own, by the same lines.
Those are the one read of the header for its number, the sides that read it, the demands, the masks and the count.
A side is counted among the workers that meet its part of the hard demands.
The media's part is the encoders' where the request carries an item.
The call then asks as an encode request's call does, lent the three lists with the pair held to the places the number reached.

The count asks no encoder.
Classic's encode stage states which workers an encoder serves as the request's filter, and its pair selection counts the workers that filter takes (`eligible` in `worker_selection.rs`; `pair_pass`).
That filter also keeps the decodes that take images, for a request that holds its decode to them.
The engine's count asks the route's rule of each worker it counts, so a host states that rule for a request that names a worker.
The cases state it as the stage does, and name its lines (`place/tests/encode/named.rs`).

Under no rule the number counts as a pair's does.
It can reach a prefill no encoder serves beside one that an encoder does.
It can reach a decode that takes no images beside one that does, for a request that holds its decode to them.
The decision held to that place names no worker, and the request is shed under `target-worker`: it takes the worker it names or none.
Such a shed names no side where the encode pass made it.

The number names no encoder, so what the call answers for its encoders stands as it is.
A shed made for the encoders keeps its own name, and so does one by the places a host states for them.
So does a gap the encode pass says over the lists whole: no pair that an encoder serves, or none whose decode takes images the request needs.
Where the call has no worker for its asks and its last ask was given up for an encoder alone, that answer stands.

A request can be shed under `target-worker` because its call's last ask could send to no pair.
For a request the encode pass is laid for, that shed names no side.
The walk of its targets writes none, where a pair's own names the side it could not send to.

The count runs ahead of the call's decision, as a pair's does.
So where a prefill is counted, a number that reaches no worker is said first, under `target-worker`.
Classic's stage answers first where the request carries an item and no encoder it may use takes it.

Where an encoder alone cannot be sent to, the call asks again, held as it was: three decisions at most.
A pair held on both sides books its decode with its prefill, as a pair's own does.
It is asked again behind an ask given up for an encoder alone, and the route's rule is asked of no list there.

A pair held on its prefill alone asks again as any pair's does.
Behind its first ask given up, a rule the request states is asked of the place the prefill is held to.
A rule that refuses the prefill there sheds the request under `target-worker`, whatever that ask was given up for.

Two parts of it are **[planned]**:

- Where the decode's side alone is the plain hash ring, an encode request the pass is laid for that names a worker is shed under `target-worker`, for the decode's side.
  An encode request's decision counts no number.

- A controller's served decision reads no number for an encode request's frame.
  The two doors differ for such a request (section 10.1).

One limit is a supplied policy spec's own.
A pair's target source holds a side only where that side's profile is the plain hash ring: the spec has no word for a side.

An encode request is placed over its three lists as a pair is over its two, and its call's decisions spend one budget as a pair's do.
Where it carries items its call makes three decisions at most.
The later ones are held to the workers the rule takes on each of its pair's two lists, as a pair's are.
That is so behind the first decision none of whose targets holds or whose encoder cannot be sent to.

It is so behind a first decision that sheds the request for its pair as saturated over a list of it.
It is so behind a shed with no endpoint for a side of its pair too, with an item and with none.
That takes a request with no hard demand, and a prefill of the lists that pairs with a decode.

The rule is asked of no encoder, and the encoders' list is decided as its caller lent it.
A shed made for the encoders stands, and no rule is asked behind it.
One as saturated is told by the decision's own word of it, and one with no endpoint names no side of the pair.

One decision names its pair and each item's encoder, and the pair's targets are tried as a pair's are.
The placement names each item's encoder beside the pair (`Placement::encoders`).

An item has one encoder: where it cannot be sent to, the decision is given up and made again with that encoder left out, and each side of the pair that could not be sent to either.
An encoder is read by its health and its circuit breaker alone: the route's rule is asked of the pair's two workers.

Three lists with no item are placed as their pair.
A request whose decode is held to the workers that take images books its decode with its prefill, whatever its caller states of asking the decode again: a decode asked again reads no image fact.
So does a request with items that demands vision or a way of processing its references: its encoders meet that part of the demand, and a decode asked again would hold the decode to it.
That decode never stands chosen.

A retry stays on its wire by its demand alone.
The host gives one number to each runtime and transport it dials.
It writes that number as each worker's fact and as the retry's demand, and it states no wire modes for a list it dials whole.
The engine compares the two numbers and reads no more of them.
So a pool on two transports is handed as one list, and no host keeps a list by wire.
An encode request's retry is held the same way, a list at a time.
Asked again for its pair alone it states no item and is held as a pair is.
Asked again with its items, its encoders are held to that number too.

Two things keep the short path of section 5.6 as cheap as it is today.
The route's rule is asked of the one picked worker.
It is asked of a whole list only behind a decision that leaves its call no placement.
That is one none of whose picks can be sent to, or an encode request's whose encoder cannot be.
So is the first of a pair's or of an encode request's that sheds the request for its pair, in the three cases the text above names.

A picker that takes turns is the exception.
Under it the rule of a single request that names no worker is asked of its whole list ahead of the first decision, but for a model whose first binding states a fact of the request (section 5.6).
A rule that refuses a worker and takes another then costs its request one read of each worker it takes.
Over a list every worker of which publishes its state available it costs none, where the rule takes a third of the list's workers or more.
The pick is made among them, still on the short path.
A retry and a request that states a demand take the full path among them.

A rule that takes none sheds the request ahead of a decision, under the rule's name.
Where no worker of the list meets the request's demands, its first decision refuses it instead, by its own word.

A pair and an encode request are held so too, over both of the pair's lists, where a picker that may decide a side of the pair takes turns (section 5.6).
No such request is shed ahead of a decision.
Where its rule takes no worker of a list, or no prefill that pairs with a decode, its first decision is made over the lists whole, and the rule is asked of both again behind it.
On a side that every profile that may decide it runs under the crate's own `round-robin`, that first decision takes no turn of a list.
A decision behind it is made among the rule's workers, as any held request's is.
Where the rule takes a worker of each list, the first decision is made among the rule's workers, and its shed or its wait answers the call.

A rule that is the same for every request of a route belongs to the list itself.
And a plain request touches neither the load snapshot nor the other fields of the request, with one exception in a gateway's own process.
Where a stage needs lease events, the lease states the text's bytes, and its characters where a stage reads a size.
Counting the characters is the one pass over a plain request's text.

A request decided inside a lent tree has the rule asked inside the tree's walk, of the pick's targets best first, so the tree stores the prompt for a worker the rule takes.
The call takes that answer and asks the rule of that worker no second time.
A request decided inside a lent placement map has it asked the same way, ahead of the map's write.

**3. Keep the placement with the request.**

```rust
// tracking/placement.rs, behind the feature `in-process`
impl Placement<'_> {
    pub fn sent(&mut self, side: Side);                    // one side of the request went out
    pub fn ended(&mut self, side: Side, outcome: Outcome); // one side ended
    pub fn id(&self) -> WorkerId;                // the worker's id, for the next attempt's `tried`
    pub fn decode_id(&self) -> Option<WorkerId>; // a pair's decode worker's id
    pub fn owes_events(&self) -> bool; // an event is still owed: a lease's, a send's or a tell's
    pub fn kept(self) -> Placement<'static>;     // without the borrowed key, to keep to the end
    // a pair's decode stands chosen: decode_again may pick it again
    pub fn decode_chosen(&self) -> bool;
    // a pair's decode decided again behind its prefill's answer, the request stated again
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<(), Unplaced>;
    // the same call, answering the key it read where the first call read another or none
    pub fn decode_again_keyed<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
    ) -> Result<Option<&'k str>, Unplaced>;
    // dropped with a side not ended: the engine hears a release before the side went out,
    // and an end of class cancelled after it
}
```

What a placement holds, and so what these calls do, depends on the request:

- **A single request.**
  Its placement holds a lease only where its pick has one (section 6).
  With no lease, `sent` and `ended` tell the engine nothing, but for a placement that owes its send (section 6): its `sent` says the send once, an `ended` with no send before it says it first, and `owes_events` answers yes until its end is said, as under a lease.
  The send is counted by every count of sends in force, or told to the session table where the request followed its key's settled pin (section 5.6).
  `decode_again` refuses a single request with a lease or without one: it has no decode side.

- **A pair.**
  Its placement holds a lease only where its first pick has one (section 6).
  That is where a stage or a count of sends takes a word of a lease, where the session table takes one and the request states a session key, or where the request states a later decode.
  With no lease, `sent` and `ended` tell the engine nothing.

- **An encode request.**
  Its placement always holds a lease: it reports its pair's two sides as a pair under a lease does.
  Of an encode side it reports the dispatch alone: the place call says it where a controller placed the request and the placement names an encoder (section 6).
  No lease stands for an encoder, so `sent` and `ended` under the encode side tell no stage and end no side.
  The host that sends an encode call counts it on the worker itself, as the gateway's encode stage does.

`place` answers a single request, a pair and an encode request with a placement, and no host makes one itself.

**A pair's decode decided again.**
A pair's decode can be decided again on its placement:

1. Under a document that picks the decode after the prefill, a caller whose request states `decode_again` is placed with its prefill booked alone.
   The decode the first decision named stands chosen.

2. When the prefill has answered, the caller calls `decode_again` with the request stated again, as its first call stated it.
   A caller that counts the request on its first decode across this call states `counted_on_decode` beside it, and the decision reads that decode without the request: one request less in flight, and one less of its key where a capped sessions rule reads that count.

3. The engine makes the request anew from what the caller stated, as it makes a first call's, and decides under the binding that request takes.
   Every fact of the decode's decision is that request's: the pair's two lists as they stand then, the request's size, its routing value and the workers it tried among them.
   The engine decides the decode on the records of that instant, behind the prefill that was sent.
   Of the prefills it writes that one's record alone and reads no other prefill's state.
   Where the list names no place of that prefill, it writes every prefill's.

4. The placement takes the first decode the engine names that can be sent to.
   Its routing key and its two profile labels stay as the first call wrote them.

5. A call that reads another key than the first call read takes the request off no count of that key: the caller counted it under the first.
   `decode_again_keyed` answers the key, and the caller counts the decode under it from then on, where it stands and where it moved.
   An answer a host keeps (`Placed::decode_again`) moves its load guard there by itself.
   That answer holds the guard across the call and says the key the guard counts under: the engine's, or the route's own where the first call named none.
   The call reads its first decode without the request under that very key, and under no other.

The order is part of the contract.
The caller asks the decode again, or says the send of the first decision's decode, before it says the prefill's end: a decode still chosen at that end leaves with it.
Behind a decode the call took, the prefill's end is said when the prefill answers, and the decode's send at its own later instant.

Where the call takes no decode, the placement stands as it stood.
A shed is answered by its name.
A decision none of whose decodes can be sent to answers `NoWorkers` and gives up the side it issued.
The caller may then ask again, send the first decision's decode, or answer its client.

**The sides of a placement.**
A host that keeps a value with each send, as a gateway keeps a worker's load guard, takes a kept placement apart into its sides.
A side says its dispatch by one call and its end at its drop.
Whoever reads the side's answer reports its outcome through a handle on the side's end:

```rust
// tracking/placement_side.rs, behind the feature `in-process`
impl Placement<'static> {
    // a single request's one side; a pair's prefill and its decode
    pub fn sides(self) -> (PlacementSide, Option<PlacementSide>);
}
impl PlacementSide {
    pub fn sent(&mut self); // this side of the request went out
    pub fn profile(&self) -> &'static str; // the label of the profile that picked this side
    // a pair's decode side: its decode stands chosen and may be decided again
    pub fn decode_chosen(&self) -> bool;
    // a pair's decode side: its decode decided again, answered the decode the request goes to
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<Arc<dyn Worker>, Unplaced>;
    pub fn side_end(&self) -> SideEnd; // a handle on this side's end
    // dropped with no outcome reported: a release where the side never went out, an end of
    // class cancelled where it did
}
impl SideEnd {
    pub fn reported(&self, outcome: Outcome); // the side ended with this outcome
    // the same for a side several readers tell: a failure reported before stands against a
    // good outcome
    pub fn reported_unless_failed(&self, outcome: Outcome);
    pub fn is_empty(&self) -> bool;           // a report through it reaches nobody
}
```

**A handle on a side's end.**
The value a host keeps with a send is often not where the answer is read: a streamed response's guard is held in the response's body, and another task reads the worker's answer.
So whoever reads the answer holds a handle, which is cheap to clone and may outlive the side.

The side's end is said once the side and every handle on it are gone.
It is said with the outcome last reported or, where none was, in the words of a dropped side: a release or an end of class cancelled.
Into a reported outcome the side writes its own name, the worker that served and the span from its dispatch to the report.
A host that asks no handle, and a handle dropped with no report, change nothing.

A side whose answer several readers tell is reported through `reported_unless_failed`.
A failure then stands against a good outcome reported behind it.

A document takes an end where one of its stages does, or where one of its admissions states a limit of tokens.
So does one that keeps a count of sends where one of its admissions states a load limit.
Under a document that takes none, a handle is empty and costs nothing: no allocation and no lock.
Under one that does, a side shares its placement with its handles: one allocation a side.
The document asked is the one the placement was decided under, whichever is in force when its host splits it.

A leased pair's two sides share the pair's one placement behind a lock of that one request.
The crate keeps the order of a pair's words itself: a prefill side let go while the decode still stands chosen holds its word back until the decode side speaks, and says it then as it stood.
A prefill that went out says its end, with the outcome reported or with the instant of its own drop.
One that never went out is released.
So a host that sends a pair's decode and no prefill orders nothing by hand.

A pair with no lease shares nothing: each side keeps its own worker alone and tells nothing.

A host that keeps sides asks the decode again on the pair's decode side, once the prefill side's send was said.
It asks first whether the decode still stands chosen (`decode_chosen`), and makes no call where it does not: the call would be refused by name, with no decision made.
It may let the prefill side go before that call or behind it.
A prefill's end that waits is said behind the decode the call took.
Behind a call that took none, it still waits.
A side that is not a pair's decode side is refused by name, with no decision made.

Whatever a request lends that second decision (its rule, its headers, its ring, its lists' admission and their workers' own calls) is asked under the pair's lock.
None of it may send or drop a side of the pair, or report through or drop a handle on a side's end: it would wait on a lock it is asked under and never return.

Nothing else is asked of a host that makes the one call (`place`).
In particular it never names a policy, never looks inside a decision, never keeps a lease and never runs a timer for the engine.

### 8.3 What is reused and what is added

The design adds no second mechanism where one exists.

| Need | Reused, as it exists | Added |
|---|---|---|
| a model's worker lists | the registry's published lists (`Generation`) | one field beside each list: the engine's value |
| a worker's health, breaker, overload, in-flight count | the worker object, read in place | one bit at a pair's decode asked again: that the caller counts the request on that decode already (section 8.2) |
| load reports | the load monitor's `LoadSnapshot` | the last report of a worker whose load call fails, kept beside the snapshot's entries, and the one read that gives it (decision 12) |
| which worker holds a prompt, by cache events | the kv-index crate's index, through two traits | the gateway's two readers of its index for those traits (section 9.2) |
| which prefill pairs with which decode | the gateway's pair index (`PdPairIndex`) | the pair classes read from it, one file (section 9.2) |
| which worker was sent a prompt | the host's own trees, of the kv-index crate's two tree types, under an index of the kind `tree`, and its placement map under the kind `hash` | one more question on the trait the host already answers for cache events, and one for the map |
| a request's lifetime on a worker | the load guard every route keeps | one optional field (decision 4) |
| the place where a worker is chosen | classic's four placement functions | one call in each |
| the rank a request is sent with | the worker object's own rank, where its registration states one | nothing: no rank choice runs behind the pick of a worker registered rank by rank, and the classic rank option is refused at the start beside the engine (section 9.2 names the two places a rank is still chosen) |
| the lease's reporting | `DecisionGuard` | `Placement`, which holds it |
| proof against classic | classic's recorders and their sheets | replays through the engine |

## 9. The gateway as a host **[partly]**

After stage 0 the gateway did not call the engine.
This section is the one change that brought it back, behind an option that is off by default (section 9.3).

### 9.1 Where classic chooses a worker

Every classic route ends in one of four functions:

| Function | Used by |
|---|---|
| `placement::select_single` | HTTP typed requests, behind the read of who decides them under an engine (`placement::OwnPlacer::decider`, section 11); the token-count route; under an engine a realtime session's set-up, by the sibling that writes no row of the selection metric (`placement::OwnPlacer::select_single_uncounted`) |
| `placement::OwnPlacer::select_single_of` | the gRPC regular stage and transcription, each behind the same read of who decides its request; a single HTTP request of a gateway under a controller, handed the controller's answer (section 11); a realtime session's set-up of such a gateway, handed the answer by the first row's sibling, which runs this function's arm for an answer and writes no row of the selection metric (section 11) |
| `placement::select_pair` | the HTTP and gRPC prefill-decode routes |
| the encode stage's own selection | the gRPC encode-prefill-decode stage |

Three are in `model_gateway/src/routers/common/placement.rs`.
They take what a classic policy reads: the request's text or token ids, its headers, its request id, its cache partition, the route's own rule for a worker, and the workers already tried.

Two places choose a worker with no policy at all (a proxied GET takes the first worker; a third-party provider's router takes the first worker of its pool).
They are not policy decisions and stay as they are.

A realtime session's set-up was the third.
With no engine it still takes the least loaded worker that advertises the `realtime` label.
Under an engine it is a `single` request of its model, and no word of the document tells it apart.
The engine places it over the regular HTTP pool, and the label is the route's own rule for a worker.
A set-up placed nowhere is answered as a typed request is.
A gateway under a controller asks it for the set-up first (section 11).
It writes no row of the selection metric, whoever decides it, as it wrote none before.
A session keeps its placement to its end: its worker's handle holds the request's load guard.
The engine hears the dispatch at the set-up and the end where the handle falls, with no outcome.

### 9.2 The change

```text
request ──> route (HTTP or gRPC, any family)
              │  has what classic placement reads today
              ▼
        the four placement functions
              │
              ├─ engine off ──> the classic policy object                 (unchanged)
              │
              └─ engine on  ──> engine.place(request) ──> Placement
              ▼
        the load guard for the chosen worker   (exists today; lives while the request is on it)
              ▼
        send ──> response ──> the guard is dropped ──> the engine hears: ended, or released
```

- **Start.**
  One function builds the engine from the routing settings or a supplied document and hands it the worker registry, the load monitor's channel and the cache-event monitor.
  With the engine on, no classic policy object is built.
  So the start makes the trees the engine is lent **[built]**, a token tree and a string tree for each model, where the document reads the prefixes sent to each worker.
  The policy registry keeps them, classic's size pass runs over them on its timer, and a worker that left is taken out of them.
  The trees take the document's numbers: its block size is a token tree's page, and a model's `index` entry states the size its trees are held to and how often.
  The longest cadence, a `sweep_s` of 4294967295, starts no pass: the trees under it are held to no size.
  Under a hash index a model has a placement map in its trees' place **[built]**: each sweep takes out the placements older than the entry's `ttl_s`, and a worker that left is taken out of the map.

  Where the start's document reads no sent prefixes, the first document a worker's label puts in force that reads them makes the trees.
  Wherever they are made, the trees take the numbers of the document in force: a label's document sizes its model's trees.

  The start makes the Grand Central crate's one start call as the last step of the context's build.
  The document is checked first against the table of stages the gateway's host hands the start, or the stock table where it hands none, and a refused document ends the start before the gateway listens.
  The engine's task follows the registry's events and tells the document's stages a worker that joined and a worker that was removed.
  With the engine on, the gateway builds its policy registry with no classic policy object: a stand-in that places nothing stands in its default and encode slots, and a worker's registration and a router's build add no policy.

- **Each request.**
  The four functions ask the engine.
  They fill `PlaceRequest` from the inputs they already take.
  A route names the answer's type and makes its load guard from the answer, in the places it made one before.

  The gateway observes classic's match ratio series from a placement that states what share of the request its worker holds (`Placement::overlap`), in blocks, or inside a lent tree in the tree's tokens or UTF-8 bytes, as classic divides a tree's match.
  It observes once for a single request, and once for a pair, of its prefill.
  A pick states that share only where its own profile reads who holds the prompt, whatever the profile's name.
  Classic observes a `cache_aware` selection that it decides by events or in a tree, so both sides of a pair where both make such a selection.

  Under a hash index a single request decided inside the placement map the gateway lends states no share, so the gateway observes nothing for it, as classic's hash decision observes none.
  Under the uncached credit, or an admission's load limit of `sent.uncached_tokens`, its pick of a holder states the head the map names, for the count of sends, and the gateway observes nothing from it.
  A pair there is lent no map.
  Where its pick states a share, it states it by what its prefill's column holds: the engine's record of sent prefixes or the model's index of cache events.
  Classic's hash sides observe none.

  For a request of more than 65,535 tokens or bytes a pick states both numbers halved together, until the request's fits sixteen bits.
  The share they state is then within one part in 32,768 of the match's.
  The stage's own test divides the match's numbers, which are not halved.
  So the series can count such a request in a neighbouring bucket, above or below, where the match's share lies that close to a bucket's edge.

  A single request's route answers by the engine's word.
  A pool nobody is in keeps its answer.
  A request the policy spec in force binds no single-request plan for is refused with a 501 under the code `no_policy_plan_for_model`, with no retry hint.
  A decision the engine itself refused reads the 500 below, judged from no pool.

  The gateway's start says which families the spec in force leaves out, in one warning.
  It names each by its plan, `single`, `pd-pair` or `epd`, with the routing settings' refusal of the plan that would have bound it (section 3.3).
  A supplied spec has no such refusal, and the warning is then said at every start where the spec binds fewer families than the routers serve.

  Every other refusal is judged from the pool, as classic judges its own.
  Where that pool reads unavailable, the refusal's line names what the engine shed the request under.
  The pair router's token count is apart: it keeps its own 503 there, and writes no refusal line.
  The engine's own line keeps its whole answer: at `debug`, or at `warn` where the engine refused the decision itself.

  A pair's route answers by the engine's word.
  It is told to wait for a slot where the prefill side's filters leave its run nobody and a prefill with an open partner stands but for its admission limit.
  It is told so too where the pair's default takes a prefill at that limit, under a profile that lists it as a hard filter.
  The route's own test is asked before that word is said, as classic asks it.

  A pair the policy spec in force binds no pair plan for is refused with a 501 under the code `no_policy_plan_for_model`, with no retry hint.
  The start's warning names that family too.

  A model with no worker on a side, or with no pair that shares a transfer protocol, is answered for that ahead of the engine, as under classic.
  A pair the engine declined under any other name is answered as classic answers a policy that picked nobody.
  So is a pair shed under the worker its request names, whatever the reason.
  The answer stands under the engine's name, for the side the engine's refusal names.

  Every other refusal, but a decision the engine itself refused, is judged from the pools, as classic judges its own.
  A side with nobody open is the fleet's own state, and it is the role, the prefills first, whatever side the engine's refusal names.
  Where both sides stand open, the role is the side the engine's refusal names, and the decode's where it names none.

  The role's pool gives the verdict.
  A pool that the gateway sheds for overload keeps its overload answer, and the refusal's line names no stage of the engine.
  Any other pool reads as unavailable, whatever stage emptied a side.
  Where the engine shed the pair and the route answers by this verdict, its refusal line names what the engine shed the pair under, and the side the answer is for.
  A route can put an answer of its own in the verdict's place: the gRPC stage does for media that no worker of the role processes, and the HTTP pair route's deep probe keeps its own 503.

  For a side that is down or shed, the client reads classic's answer for the same fleet.
  A side that is vetoed whole and not shed is apart: over its overload thresholds with shedding off, or under a liveness doubt.
  The engine's default crosses such a veto, as classic's does, and a stage can still shed the pair.

  Such a side counts here as open while a pair stands over the vetoes alone.
  That is a prefill and a partner of it the request may use, each ready, with its circuit not open and not shed.
  Both sides then stand open, and the role is the side the engine's refusal names.

  A decision that the engine itself refused reads a 500 under the code `grand_central_decision_failed`: no retry hint, and no retry by the gateway.
  Single and pair routes answer it alike, and the encode stage for a request that carries an item.

  A request that an admission of the policy spec holds waits in its route, with no byte sent **[built]**.
  The route keeps the ticket, waits for its turn and asks the engine again with it.
  The ask states the wait left to the first ticket, so a request that is held again waits no longer than that.
  The crate's `RequestHold` keeps the ticket and that wait for the route.
  Every route that asks for a new arrival waits so: a single request's, a transcription's, a realtime session's set-up, a pair's and the pair route's token count.
  An encode request with an item waits so too, under an admission of an `epd` binding.
  The engine is asked for it once ahead of its turn: no classic line and no second ask follow the miss.
  One with no item is a pair's, and waits as a pair does.
  A gateway under a controller holds a request too: its route asks the controller again with the ticket, at the turn the controller tells.
  The standalone service holds an encode request of an `epd` binding the same way: a frame with an item takes a ticket there, and no encoder until its turn.
  With no answer in time a gateway places no request of a band that its own spec holds, and the request gets the gateway's own ticket.
  A request that has a ticket keeps it, and the gateway asks again.
  An ask that cannot leave, now or later, ends its ticket: the gateway gives it up, and its own engine decides.
  A gateway beside its priority scheduler holds no request: its table does not say that it holds requests, and every check of a spec there refuses `enforce` at its `mode`.
  When a session stands, the gateway asks once for each ticket it holds.
  A new leader keeps an older leader's order **[built]**: it files such a ticket by band, then by number, ahead of its own.

  The hold's refusals carry `Retry-After`, the hint the engine drew for the request.
  A hold at its cap answers 429 under the code `policy_hold_full`.
  A wait that ran out answers 429 under `policy_hold_timeout`.
  A shutdown closes the step ahead of its drain.
  Each held request then answers the shutdown's 503 under `server_shutting_down`, and so does a request that would take a ticket behind the close.
  Each is a limit and no pool's state: the gateway writes no refusal line for it, and its retry layer does not ask again.
  A client that leaves gives its ticket up, behind its turn too.
  A full hold and a closed step are the engine's typed word of a refusal (`Unplaced::refusal`), read where a limit's refusal is: every route answers them, behind a pool nobody is in, which keeps its own.

  The start refuses an admission under `enforce` beside the priority scheduler, at its `mode`: a request waits for its class in one hold alone.
  With no controller it also refuses the admission at which the caps of such admissions reach `max_concurrent_requests`, at its `queue_size`: a held request keeps its place in flight.
  Under a controller `queue_size` is the fleet's, so the gateway refuses no spec by it.
  It keeps fewer held requests than that bound instead: the next one that would wait is refused as at a full hold, and its ticket is given up.

  A pair that had its turn takes its prefill slot like any pair.
  Where the slot comes later than the turn's five seconds, the pair asks again as a new arrival, inside its first ticket's wait.
  With the prefill admission on, a pair that leaves that queue for a hold is counted there under `unavailable`.

  The fourth is the encode stage's own selection **[built]**.
  It takes the pair of a request with no item from `select_pair`.
  A request that carries an item goes to the engine with its three lists, in one call (`encode_by_engine`), where a prefill and a decode of the model can pair.
  Each item is stated its key as the text the classic encode policy reads.

  References that carry per-item hints go to the encoders that apply them.
  For such a request the stage states that every other encoder hands to nobody, in a second set of columns a generation keeps.

  The ring the items are lent is the one the classic encode policy reads for the generation the lists are read from.
  That is the generation's own once it is filled, and the kept one until then.
  The request states the first of its route's three rules: a decode states its runtime.
  The classic lines hold each worker of the pair to an encoder's runtime, and the encode pass holds the prefill alone to it.
  A decode that states none is stated to take no images, so the pass prefers none the route refuses.

  Where the prefill's side of the pair runs consistent hashing, a request with an item that names its worker is held by the engine's own count.
  A count that takes no prefill holds nothing, and the request is placed as one that names none (section 8.2).
  The count asks the route's three rules of each worker it counts.
  Classic counts among the workers that an encoder it may use serves.

  So a number can reach another worker under the engine than under classic, reach nobody under one of the two alone, or reach a worker the encode pass refuses.
  The engine's first ask then places nobody where classic places the request, or places it where classic refuses it.
  Behind such a miss the number is counted once more, as classic counts it (below).

  Where the decode's side alone runs consistent hashing, the engine places no such request (section 8.2), also where classic places it.
  A number that reaches no worker is the engine's miss too, said ahead of the binding's verdict below.
  For the first ask the gateway's whole rule for a request that names its worker is **[planned]**: behind a miss the stage states it (below).

  A request the engine places nobody for is answered by the stage's classic lines.
  They name the gap as they name it for a classic request: of the encoders, or of the pairs an encoder serves.
  Where they name none, they ask the engine the whole request once more, with their own filter of the pair in the three rules' place.
  That filter leaves out a worker no encoder they may use serves, and such a worker can stand in the way of a pair they place (section 8.2).

  What the engine places then is the answer.
  A plan the document does not bind and a decision the engine refused are answered at that ask as at the first (below).
  Where it places nobody otherwise, they ask it for the pair alone, by one more call, and let a placed pair go.
  The stage then judges each role's pool, as for a classic request it cannot place: a 503 while the model's workers stand.

  That second ask is a stopgap, as the route's first two rules are.
  Which decode an encoder serves is the class rule's to know, and its read of a decode is **[planned]**.
  It ends the second ask and those two rules.
  The route's third rule holds each side of the pair to the request's cache partition fields.

  Encoders that hand a prepared input on are a class the engine reads **[built]**.
  An encoder serves a prefill of its runtime that states the same contract, one text the engine compares whole (`EncodeHandoff::PreparedInput`).
  The gateway composes that text from four words of a worker's contract: the model's revision, the processor's contract, the embedding's dtype and its backend.
  A worker whose contract the classic rule takes on no side states none.
  The encode pass places one item among those encoders as classic's lines do, by the bounded walk.

  It spreads several items as they do, over the encoders that hold fewer than two requests and fewer than their limit.
  Each such encoder takes a contiguous chunk of items, placed by the chunk's first item (`EncodePlaced::runs`).
  Where fewer than two encoders are that light, one encoder takes the whole request.

  The request states a second rule of its route there: a decode of such a runtime is one that an encoder serves, by the classic rule's own test.

  With no shed option, encoders that are all over their overload thresholds take the items under both **[built]**.
  The encode pass lifts the veto where it left no encoder open (section 5.6, step 8).
  One fleet differs from classic there still, and it is **[planned]**: an encoder over its thresholds beside one under them.
  Classic may use the first where the second serves no pair it can place.
  The engine keeps the veto while an encoder is open.
  So classic places the request where the engine's reads the 503, or the two place it on two pairs.

  Four answers are not the classic lines'.
  Prefills all at their admission limit make the route wait for a slot, as a pair's do.
  Where a prefill and a decode can pair and the document binds the model no encode plan, the engine declines the request under `binding`, behind a named worker's answer.
  That request is refused as a pair with no pair plan is: a 501 under the code `no_policy_plan_for_model`, with no retry hint.
  A decision the engine itself refused reads the 500 above, as a pair's does.
  And a limit's refusal of the policy spec reads the 429 of [the rate limit's page](rate-limit.md#the-answer).

  A gateway's encode side runs consistent hashing, round robin or random, the three policies its configuration takes.
  Under the first an item's encoder is the one the classic policy's walk names.
  Under the other two the picks are another sequence of the same shape.

  Where the document asks a pair's decode again, the two pair routes make one more call between the prefill's answer and the decode's dispatch (section 8.2).

  The gateway's own id of a request reaches the engine too (`PlaceRequest::explain_id_header`) **[built]**: the id its response's `x-request-id` header shows.
  Under a policy spec that keeps a sample or issues session ids the gateway states its own request id under `x-smg-request-id`, and a client's value there is replaced.
  Under a spec that does neither the gateway neither writes nor reads that header, and a client's value stays as it came.
  A configuration that names that header for a use of its own is served as for any header it names so.
  Named as a request id header, it is read and rewritten by the request-id layer where it is the first configured header that is present.
  No worker is sent the header in either case.
  The gateway writes the header in a layer of its own, inside its edge layers and behind the layer that chooses the id.
  It installs that layer under a document that keeps a sample or issues session ids, and under no other.
  The choice is made once, at the gateway's start: a document put in force later on the running engine does not move it.
  Where a later document does either and the start's did neither, the engine reads what stands under that name, as its bytes.
  The explain route asks by UTF-8 text, so a decision kept under bytes that are no UTF-8 text is not found through it.
  No path of the gateway puts such a later document in force today, and the piece that adds one makes the write follow the document.
  The function that fills the engine's request states the header's name.
  The engine reads the id off the headers a route already hands its placement, under a document that keeps a sample or issues session ids, and under no other.
  Under one that issues ids it derives the request's session id of it, through the value the placement lends the request.
  No route states the id by a word of its own, and a gateway that places with its classic policies writes and reads no such header.
  Inside the gateway it is a request header like any other: a request plugin sees it, and a document that names it as a header reads what stands there.
  A kept decision is found by the id where the route states no id of the request's own, and an id of the request's own wins (decision 7).
  The id in a request's body is stated as its own by the regular HTTP router where it reads the body, by the HTTP pair router, and by the gRPC pipeline.
  A request whose route hands its placement no headers states no id of the gateway's: a Responses request of a Harmony model on the gRPC route, and the HTTP pair router's health probe that generates.

  A retry held to its wire is placed over the pool's whole list and stays on the wire by its demand (section 8.2) **[built]**.
  The gateway gives each runtime and transport it dials one number.
  It states that number of each worker where a list is first lent to the engine, and a retry states its wire's number as its demand, as does a first attempt its route pins to a wire.
  A request pinned to no wire states none.
  The route's own rule for a worker still holds beside the demand.
  An encode request that states a demand is held to it a list at a time (section 5.4).
  The gateway's encode request states one more demand, the pipeline its references are pinned to, where they are pinned to one **[built]**.
  No stage name of section 5.4 reaches a client: the stage's classic lines name a request's refusal.

- **The request's end.**
  The placement stays with the request's load guard, which every route already keeps for as long as the request is on its worker, streamed or not (decision 4).

  The engine hears the dispatch where the guard is made, or at the send for a guard a route makes ahead of its send, and the end where the guard is dropped.
  It hears a guard dropped before its send as a release, abandoned.
  Two guards are made ahead of their sends, both a pair's: the decode's, behind the selection, and the prefill's, where its load is acquired (with prefill admission, under the admission's lock).
  The prefill's is a plain guard under the route's key.
  A route says the prefill's send where the prefill's request goes out, a batch once for all its sub-requests.
  There the guard takes the engine's side, and counts under the routing value the engine names from there on.

  Classic's `least_load` credits the worker it picks among several with the request's work at the pick, until a report of that worker sampled behind the pick, and takes no pick back (`decide` in `model_gateway/src/policies/least_load.rs`).
  The engine's counts of sends take a send at its dispatch, and a pair's decode where its side is issued.
  So of a pair that a route refuses between its selection and its send, classic's count keeps both sides and the engine's keeps the decode alone.
  The maintainer decided on 2026-11-24 (decision 16) that the engine's count stays, and that a request that is never sent is not counted.
  That decision was turned for a pair's decode alone.

  The regular HTTP router's typed route and its streamed pass-through tell the engine that end's outcome, through the handle of section 8.2: the status the route records on the worker, and its class by the gateway's one mapping.
  An answer read whole is reported through the answer the route keeps, where the route records its status.
  A streamed answer is reported by its relay, through the handle the route asked of the guard: the head's status at the stream's end, or the status of a cut behind a good head.
  A client that left is reported by nobody, and so is a client's own body fault on the pass-through.
  These routes state no time to first token and no tokens.

  The HTTP pair route tells each side of a pair its own answer, not the pair's one answer on both.
  The answer is the status that side's worker answered, or the status the route made of that side's failed call.
  The request's own timeout is the exception (below).
  A prefill that answered well ahead of its decode's send, or beside its decode's write, is told as status 200, whatever success status its worker gave.
  The route's read there keeps the body and no status.

  The route tells a side through that side's own guard, where the guard stands, and keeps no handle on a prefill's end, which waits for no reader.
  The streamed decode's relay holds the route's one handle, asked of the decode's guard.

  A side the gateway dropped is told by nobody: the partner of a side that failed first, a prefill a fan-out never sends, a decode never sent.
  So is a decode already sent on the concurrent write, where the route refuses its prefill's handoff: the prefill was told its good answer.
  The route's count request, placed on one worker, is told as a single request is.

  Three events are told otherwise than the circuit breaker records them.
  The first two are of a pair sent both sides at once, its prefill read whole.
  In the first, the decode fails behind a prefill that had answered.
  The engine hears the prefill's own good answer and the decode's failure.
  The breaker records that failure on the decode alone and nothing on the prefill.

  In the second, the request's own timeout ends the pair.
  The breaker records the timeout on both workers, but for a prefill whose body was cut while it was only consumed: the cut's 502 stands on it.
  The engine hears the timeout on the decode and on a prefill whose own call met it.
  A prefill that had answered is told its own answer.
  A prefill still in flight is told no outcome: that side ends as a cancelled completion, as any end nobody reported does.

  The third is of the two other shapes.
  There a prefill's refusal is recorded on its worker at its head, and told behind the read of its body.
  A request that ends otherwise during that read tells the prefill nothing: a client that leaves then, or a decode that refuses then on the concurrent write.

  A single request on the gRPC wire tells its end through its stream, an answer read whole too: every answer of that wire is read through one stream.
  The execution stage asks the attempt's selection for the handle once the dispatch has returned, and hands it to the stream its call opened.
  The stream tells a clean end as the worker's 200, and a failed one by the status the circuit breaker samples for it.
  A reader whose own stop ends the generation tells that good end where it lets the engine go.
  The stage tells an attempt that opened no stream: a call that failed, a deadline that passed before the call answered, an embedding's one sample.
  Where an embedding's inputs fail in different ways, its status is that sample and its class the first failure's.
  A batch of prompts is one placement, told as one status: the first failure one of its streams meets, or the worker's 200 once every stream ended well.
  Nobody tells a client that left, a reading the gateway gave up, or a failure the breaker takes no sample of: the request's media, a constraint the engine could not continue under, a constraint the worker refused.
  This wire states no time to first token yet.
  The end of a generation states its tokens in and out, one that its reader's own stop ended too, and a pair states them on its decode's end alone.
  It states the cached part of its tokens in too, where its worker states one, and a pair states its prefill's.
  An embedding and a classify state their prompts' tokens and no output.

  A pair on the gRPC wire tells each side its own end, however its two sides are sent.
  The decode is told as a single request is: by its stream, or by the stage where its dispatch opened none.
  A failed dispatch's answer bears the decode's end only where the breaker charges the decode.
  A decode sent behind its prefill is told once it was sent, on the worker the request went to.

  A decode counts as sent once its send is said, and a deadline that passes then is the decode's timeout, as the breaker charges it.
  One request sent one side behind the other says the send once its prefill answered.
  A batch of prompts on that shape says it with the dispatch, as before, and so does a pair sent at once whose decode waits on its prefill's media identity.
  Their deadline is told as the decode's timeout though its call was held back.

  The prefill is told through its load.
  Its dispatch tells a failure where it records one, and its good answer once.
  That is at its drain where it goes out first, and at its first response where both sides go out at once.
  With the prefill's silence bound off the route reads nothing there: the good answer is told where the call returned, as the breaker samples it.

  A reader that meets a failure on the prefill's stream tells it as that reader charges the breaker.
  A streamed answer tells the engine's own report of a failed request, and a collected answer does not.
  A collected answer reads the prefill's stream first: a deadline that passes under that reader is the prefill's timeout, and the unread decode is told nothing.

  A request of several samples and a batch of prompts place each side once.
  Every child tells the pair's one prefill side: a replica of the prefill's load keeps the handle of the load it was made of.
  A child's failure stands against a sibling's good answer, whichever is told last.
  Their decode streams tell one end between them, and each takes its share of that end before any of them is read.
  A side the gateway dropped is told by nobody: the partner of a side that failed first, a decode never sent.

  Three ends of such a pair are told otherwise than the breaker records them.
  A partner retired off the request path is told nothing, while the breaker still takes its late failure.
  A prefill told its good answer keeps it where its reader is dropped: a client that left, a decode that failed.
  A collected answer's failed prefill stream is one charge of its request on the breaker, and one end of each attempt for the engine.

  Three more follow from where an end is told.
  A fan-out's prefill stream that fails behind every sample's last message is told to no load, and the prefill keeps its good answer.
  Each sample let its load go at that message.
  A request of over thirty children hands on the answer of its first failed child in their order, so a decode's end another child's answer bore is told by nobody.
  A decode that ends clean with no message is told the worker's 200, as a single request's stream is.

  A route tells every answer of its workers or none, and each route that places a request tells them.
  The multipart transcription route tells each attempt where its breaker takes its sample, with the same status: a send that failed, a head it left to another worker, an answer read whole, and a streamed answer at its relay's end.
  A form that could not be built reached no worker and tells nothing.
  An end nobody reported reaches a stage as a cancelled completion: a client that left a good stream, on this route as on the typed one.
  It carries the time since its dispatch and no other measure.

- **Membership.**
  The gateway's value for a model's workers gets one cell for each list, which the engine fills.

  The pair classes a gateway hands with a pair's two lists are derived under the pairing of the document in force: beside a supplied document the registry takes that document's `plans.pd-pair.pairing` at its build, and no request reads it.

  On the wire that carries one runtime's request the classes also state each prefill's first partners: its partners on its own known runtime (`PartnerClasses::number_first`).
  The engine makes a pair among the prefills with a first partner open and those partners while there is one, so a pair on one known runtime goes ahead of a pair with a worker whose runtime is unknown, as under classic.
  The other wire states no first partner, and a fleet whose every partner would go first states none either.
- **The rank.**
  A data-parallel worker registered rank by rank (every registration reads the worker's width and registers one worker a rank; an HTTP worker whose load route does not hold a row for every rank stays one worker, unless its host keeps a load source of its own for it) is the shape the engine serves in full.
  Each rank is then a worker object, and a record of its own in its list (`Candidate::dp_rank`, section 5.3).
  The record reads its own rank's named values (section 5.8).
  A stage that keeps load reports is told each rank's own report, under that rank (`Signal::Load`).
  `Candidate::engine` is the same number on every rank of one such worker.
  The request is sent with the rank of the record the engine picked: where a record is one rank, no rank choice runs behind the pick.
  A rank is chosen behind the pick in two places, each by classic's own code, with the engine on as under classic, and each inside a worker registered once for all its ranks: on the HTTP pair route, under a connector that holds both sides of a pair to one rank, the route's own turn names the rank both sides are sent to; and under the gateway's `--grouped-dp-sticky hash`, the gRPC dispatch pins a single request that has a sticky key, and where the runtime allows it a pair's prefill side, to that key's rank.
  That option is refused beside a supplied document.

  The gateway's rank option (`dp_minimum_tokens_scheduler`) is refused at the start beside the engine, under the settings' own document and under a supplied one.
  A worker object that stands for several ranks states no rank, and outside those two places its request is sent with none.
  A route that can name no rank to its worker, the multipart transcription, sends with none to the engine of the record picked, a rank's record included: the engine places the request among its ranks, and the record's count holds it.

The change also wrote again three small things that stage 0 took out with the earlier integration: the gateway's two readers of its own index of cache events for the engine (about 70 lines on main today), the pair classes read from the gateway's pair index (one file of 404 lines), and the cell beside each published list.

The bar for that change:

1. It adds no file of policy logic to the gateway and no branch on a policy's name.

2. No route gets an engine branch.
   The call sites are the four functions, and one call in the two pair routes between a prefill's answer and its decode's dispatch, where the document asks the decode again.
   A route that tells an outcome makes one more call where it records the status on the worker.
   It makes it on the answer it keeps, on the guard itself for a side of a pair, or on a handle asked of the guard for its stream's reader.
   On the gRPC wire the stream is that reader, and the execution stage hands it the handle.
   A classic request makes the same call.

3. With the engine off, a classic decision pays what rule 5 names and no more, counted in the gateway's decision bench.

   With the engine off, neither pair route makes the one call of the second point.
   Each route asks the pair's first answer once, where it decides how the pair is sent, and builds no ask for a decode the classic policies picked.
   A classic pair sent prefill first still pays that test, the holder of its decode ahead of the send, and on the HTTP route the cell a moved decode is written to.
   The decision bench runs no route's attempt, so it does not count that cost.
   It was counted once by a program built for the count, under Callgrind, on the lines the second point added.

   With the engine off, an outcome's report through the answer returns at its first test, of the answer's engine side.
   The HTTP pair route's count request pays that test.
   A streamed answer pays the route's ask of its guard and its reader's test of an empty handle.
   A report on a side of a pair through its guard returns at its first test, of what that guard keeps.
   A pair's streamed decode pays what a streamed answer pays.

   On the gRPC wire the stage's ask returns at the answer's first test, a pair's at its decode's answer, and the request's stream is left as it is.
   A pair's prefill load returns at its first test of what it keeps, where its dispatch tells its good answer.
   A replica of a classic load keeps nothing, and allocates nothing it did not before.
   The decision bench's `--end` flag counts a report against a cell that reports nothing.
   A pair of release builds counts what no cell runs: the gRPC pair and the count request.
4. With the engine on, every classic test of the gateway passes under the settings' own document.

### 9.3 The options

| Option | Meaning |
|---|---|
| `--grand-central on\|off` | who decides, for the whole process; default `off` |
| `--policy-spec FILE` | run this document in place of the one the routing flags mean |
| `--print-policy-spec` | print the document the routing flags mean, as a gateway's own process runs it, and exit. A controller refuses some prefix rings of it, or keys them short (section 3.3) |

They came back with the change (decision 9).
No released version has them.

In a gateway whose every router is a third-party provider's, `on` changes nothing: no engine starts, the classic policies stay, and the start says so in one log line.
A document supplied beside such a mode is refused at the start, by the mode's name.

## 10. The controller **[partly]**

The controller is the binary `smg-grand-central`.
This section fixes the direction.
The switch is made in steps: 10.1 says what is on main.

### 10.1 On main

It starts from a policy document (a watched file, or a folder it keeps).
It serves gRPC on three listeners (gateways, operators, standbys) and HTTP on an admin listener (probes, version, metrics).
It elects a leader by a leader lease, held in the process, in a file, or in a Kubernetes Lease object.
That lease is not the lease of section 6.

A take of the lease stands above every term its election read or was told.
Three witnesses can show a leader a term its lease's record never did: a gateway's term floor, a standby's hello and the leader's own log.
The leader then leaves the lease, and the next take stands above that term.
A floor or a hello's term is believed within a range, and the terms one process moves this way have a budget.
The log's word is the replica's own: its take is left in its own step.

A term that leaves none to take above it is refused, whichever witness shows it, and the leader keeps its lease.

Its data stands in an in-memory store (`store/memory.rs`), in the worker crate's registry of worker objects and its load monitor, in the worker host's tables and in the engine's own tables:

| Data | Filled by | Note |
|---|---|---|
| worker records | the `RegisterWorker`, `PatchWorker`, `DeregisterWorker` calls, and the leader's own discovery | [below](#the-notes-of-the-data-row-by-row) |
| worker objects | the write of each worker record, in one step with it: a call's or the discovery's on the leader, the applier's on a standby | [below](#the-notes-of-the-data-row-by-row) |
| health | the worker crate's health checker over the worker objects, on the leader | copied into the records |
| loads | the worker crate's load monitor over the worker objects, while the replica leads: a poll every 10 seconds, and the load records on the workers' streams | [below](#the-notes-of-the-data-row-by-row) |
| cache index | a follower of each worker's cache events | [below](#the-notes-of-the-data-row-by-row) |
| leases | decisions | [below](#the-notes-of-the-data-row-by-row) |

#### The notes of the data, row by row

- worker records: discovery is behind a feature the image builds;
  a record it writes asks for the worker's cache events where the document in force at the find reads them for the worker's first model, and behind a document applied later the leader's discovery states that word again for the records it wrote

- worker objects: a second form of the same workers, of the worker crate's type;
  each states its registration's overload thresholds over one default, which its start states (8 queued requests and 0.8 usage by its flags' defaults), an external record's over none, as every record's is while the document in force switches the default off, and the load monitor judges by them while the replica leads;
  an object's status leads its record's, and a single request's decision reads the workers here

- loads: a single request's decision is given the monitor's snapshot where the document reads reports and keeps none;
  the store holds no load table

- cache index: an index in the worker host's KV tables (`worker_host::KvTables`), which the holder of the worker objects is handed;
  a decision reads it through the engine's two index traits (`worker_host/kv_read.rs`): for a single request of token ids of a model whose index holds a block, and on a pair's side beside the engine's own record of sent prompts, which can speak there for a worker the index holds no block for.
  On a pair's side the record can speak for every worker on a request given as text, or under a side's profile that reads the record alone (`source: predictor`).
  Under a tree index a single request reads no record, unless its profile is named no row and is handed its column whole.
  While the index holds no block, a single request of token blocks that is named its rows can be decided in the controller's own tree of sent prefixes (section 4.5)

- leases: not replicated to a standby: a replica that takes the lead learns a gateway's single leases and its pairs' from the pages behind its hello, where they list them;
  a lease that counts for its session key steps that key's count on its worker's object, which a controller's in-flight cap reads (10.2);
  a single request's session pins are the engine's own table, one for the store's life, and a replica that takes the lead restores the ones a gateway's pages list

The gRPC service (`crates/grand_central/contracts/grand_central.proto`):

| Call | For | On main |
|---|---|---|
| `Decide` (stream) | a gateway asks for one placement | [below](#on-main-call-by-call) |
| `Session` (stream) | a gateway reports dispatched, completed, released | [below](#on-main-call-by-call) |
| `WatchWorkers` (stream) | a gateway follows the worker list | [below](#on-main-call-by-call) |
| `RegisterWorker`, `PatchWorker`, `DeregisterWorker` | operators | served |
| `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec` | operators | [below](#on-main-call-by-call) |
| `GetSnapshot`, `Explain` | operators | [below](#on-main-call-by-call) |
| `Leader` | anyone | served by every replica |
| `Replicate` (stream) | a standby follows the leader | served |
| `StepDown` | an operator hands the leader's lease over | [below](#on-main-call-by-call) |
| `WatchRegime` (stream) | an autoscaler follows the overload word of each model and zone | served by the leader |

#### On main, call by call

- `Decide` (stream): served;
  the gateway's regular HTTP router asks it for a single request

- `Session` (stream): served in part: hello, dispatched, completed, released and a gateway's veto.
  The policy document is pushed behind every welcome where the controller holds one, and at each generation that enters.
  The gateway's answer is kept.
  A controller restores the single leases and the pairs' sides a gateway lists on the pages behind its hello, on protocol 3, and the session pins they list behind them.
  The reference link lists its single leases there and each side of its pairs', and its sessions' pins behind them, a pair's side's too.
  A hello says whether it and its pages state all its gateway holds (`Hello.resume`), and the reference link says so where its list is whole.
  Behind one that says so on protocol 3 and counts nothing, a controller releases each dispatched side it still holds of that gateway.
  A gateway under a controller's address says its hello on it, puts each pushed document in force and reports the requests its controller placed, and the end of one its own engine decided behind an ask.
  It says the veto of its own circuit breaker there

- `WatchWorkers` (stream): served by the leader, and by a standby while it is synced with its leader's log: the leader's rows and events, at the leader's places.
  A standby that is no longer synced ends its open watches as it refuses a new one

- `ApplyPolicySpec`, `GetPolicySpec`, `RollbackPolicySpec`: served where the controller keeps a folder;
  under a watched file an enforce and a rollback answer read-only, and a controller with standbys must use a file.
  An apply in audit mode is served under both: the spec it hands over runs as shadows beside the standing spec's bindings.
  Under a file it is written nowhere, and the file's next spec ends it.
  No dry run of an audit is served

- `GetSnapshot`, `Explain`: served by the leader;
  `Explain` only for decisions that were sampled.
  A standby that is synced with its leader's log answers three slices of the snapshot under its own name: the leader's worker rows and spec status, as the log told them, and its own cache index's summary.
  It refuses a request that names the health, the loads, the sessions, the leases or the gateways, whole and by the slices' names: they are its leader's own state, which no entry of the log carries

- `StepDown`: served by the leader: a bounded wait for one standby to hold the log's head, then the lease is released, and the answer comes once the replica leads no more.
  A named successor steps first: the wait is for that standby, and its name ends each standby's stream.
  The release states half a renew period, which a candidate that reads no name waits out

A `Decide` request of the single phase is decided on one of a fixed set of threads (the model picks the thread) by `InProcess::decide_without_lease`, over the list of the model's workers that the worker objects' registry publishes.
A pair's request at its prefill is decided there too, over the registry's two lists of its model.
Its answer carries a lease a side, or the prefill side's alone where its frame stated the later decode.

A frame's model is read as the worker crate's registry reads a request's.
A host states the wildcard `unknown` for a request that names no model.
An SMG gateway's regular HTTP router states the one model its workers name instead: for a typed request that names none, and for a body it streams through unread.
Where they name none or more than one, it states the wildcard.
A frame that states the wildcard is decided over the registry's lists of every worker: a single request's, a pair's and a decode call's alike.
Any other name is read as written, an alias with it.
A frame whose name nobody serves is decided over no list, and shed `NoEndpoints`.

A decode call that names a lease goes to the thread that keeps that lease's file.
One that names the pair's lease is decided behind the prefill that lease holds, by `InProcess::decide_decode_without_lease`, and its pick is issued under that lease.

A prefill request, or a decode request that names no lease, stands alone where its plan pairs no side of its phase: it is decided as a single request is, over the registry's list of its own phase's workers, and its lease is a single's.
The token count of a prefill-decode mode (section 3.3) is not decided this way: it is a single request over the prefill workers, the wire cannot say so, and a controller reads the single workers' list for it, which such a fleet does not have.

An encode request states its items on a frame of the encode phase (`DecideRequest.encode`), with a key or with none, and 256 keys at most.
A longer list is refused as out of range, and so is a frame of another phase that carries items: no frame with items is decided without them.
Such a frame is its pair's one request.
It is decided at the prefill phase, for both sides of the pair and for each item's encoder, by `InProcess::decide_encode_without_lease` over the registry's three lists of its model, with the holder's pair classes and its encode columns.
Its pick is issued as a pair's is, with no lease for an encoder, and its answer names each item's encoder beside the decision (`DecideAnswer.encode`).
The answers come in a pair's order, and a request with a key takes its encoders' list as a third list in it.

A decode asked again names its lease and states no items.
A frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan, are answered `Busy`.
By the contract the gateway decides such a request locally (`crates/grand_central/contracts/grand_central.proto`) **[planned]**: the gateway's two pair routes ask for a pair's later decode, and its gRPC encode stage for an encode request and for that request's later decode.
No gateway asks for an encode request with an item that names its worker, yet.

The crate's own client states the items.
A handle asked over a link takes an encode request at the prefill phase, as the engine's entry takes it in process, with its items (`DecisionGuard::asked_encode`), and its frame states the encode phase.
A session key in its hash form crosses as the session's value under the encode phase.
The controller reads the key back under that phase, so the pair's session is the one the request has in process.
The items' one key crosses where the host states one, with a form or with none: one with no form still places the items as one, with no affinity, as in process.
The handle is a pair's, and it reads each item's encoder from the answer, in the keys' order.
The link refuses a frame whose items are out of range by the controller's own check and sends nothing, so no such frame ends its stream.

A frame states whether the request's own id handed its session key.
Where it says so, a controller's prefix ring places that request by its prompt, as a gateway's own process does (section 8.1).
The frame of a host older than that field says nothing, and under it the id's key places as any other.

A frame may state the number its request names its worker by (`DecideRequest.named_worker`): a single request's frame, one that stands alone at a side's phase, and a pair's.
Its host reads the number under the target source of its binding (section 8.2) and states it.
A text that is no number crosses as the widest number, which reaches no worker.
Under a document whose binding for the frame names that source, the controller counts as the one call does, by the same function.

For a frame decided over one list it counts from 0 and in the order of its own list, over the workers the asking gateway can be sent to.
Those are the places the gateway may take by its reach and its wires, that none of its standing vetoes holds back, and whose worker object is available by its own test.
The frame's one decision is held to the worker the number reaches.
The request goes to that worker or is shed with no endpoint, under `target-worker`: where the number reaches no worker, or that worker cannot take the request after all.
Where the gateway can be sent to no worker of the list, the request is decided as one that names none, and carries neither its session key nor its client's key.
It reads no place its frame states either: under `prefix_hash` the controller's own ring places its prompt.

A frame that states no number is decided as it was, and the frame of a host older than the field states none.
No encode request's frame is read for the number **[planned]**.
The one call of a host's own process holds an encode request to the worker it names (section 8.2), so the two doors differ for such a request.

A pair's frame states one number for its two sides, as one header gives a gateway's own process one (section 8.2).
The controller counts it as the one call counts a pair's, by the same functions, over the two lists as the asking gateway may take them: each side's places by its reach and its wires, the places its standing vetoes hold back as that side's mask, and each worker object's own test.
The frame's one decision is held to the places the count reaches: the prefill's and the decode's where both sides' profiles are the plain hash ring, and the prefill's alone where the decode's is not.
Where the decode's side alone is the ring's, the decision is lent the decodes the gateway can be sent to and counts the number itself, behind the prefill it picks (`Constraints::target_worker`).

A number that reaches no worker on a side sheds the pair with no endpoint, under `target-worker`, and so does a named worker that cannot take the request after all.
Where no prefill is counted, or none opens the pair, the frame is decided as one that names none, and keeps its keys.
Where every decode is over its thresholds and the binding steers such a pool, the decode goes by load and its number is not read.
A pair's frame that states no number pays one test of it.

A frame that states its later decode keeps that word (`DecideRequest.decode_later`).
Its decode side is filed chosen, with the one decode the held decision named: it books nothing and waits under no dispatch deadline.
A decode call behind it (`DecideRequest.decode_of`) is refused as one whose decode never stood chosen where the call's frame names its worker and the decode side of the binding reads the number, and the gateway sends the decode the first decision named.
The call is judged by the policy spec in force at the call, whatever spec decided the first frame.
A call whose frame leaves the number out is decided again as any pair's decode.

Every frame states its request's demands from protocol 2 **[built]** (`DecideRequest.demands`), an encode request's too.
The controller keeps the workers that meet them ahead of every stage, each side by its role's part.
Where an encode request carries an item, its encoders meet its runtime and its media's parts, and its pair every part but the media's.
With no item its pair is held as a pair's own.
The controller's count passes over a worker a demand leaves out, as a gateway's own process does.

The placing call's frame states the size of its request's body in tokens **[built]** (`DecideRequest.body_tokens`), over a session of any protocol.
A limit of tokens charges that size where the controller counts the request, and nothing else reads it: a decision places by the prompt's count, as before the field.
A request that states none is charged one request and no token.
So is one that a handle asks by itself: such an ask states no size.

A frame that demands vision is held to the workers that take images.
A registration states that bit (`WorkerSpec.vision`) **[built]**, the log's row tells it, and the handle sends that part as it sends any other.
A shed keeps its demand's stage through the handle, and six names of the engine's own: `binding`, `target-worker`, `decode-later`, `profile-override`, `admission` and `admission-limit`.
An encode request's later decode is declined under the third, and a request that names a profile its binding cannot take under the fourth.
An admission sheds a request at its cap under the fifth, and a limit of its admission refuses one under the sixth.
Any other stage reads `controller` there.
So do the encode pass's own stages, which name the shed of an encode request whose demand no encoder meets.
`wires` and `vision` also name the controller's own shed of a gateway's reach and of an encode request's media, as they do in process.
What a worker states for the other demands crosses already **[built]**: a registration states it and the log's row tells it, so a standby and a watcher hold it.
A worker that a controller finds states two of those facts by its own word **[built]**: whether it processes media by reference, and whether by the gateway's own pipeline.
The controller reads both of the worker's runtime, its wire and its `mm_processor` label, by the worker crate's rule.
A gateway's own selection reads a worker by the same rule: its file calls the worker crate's two functions.
A worker whose row states none meets no demand for media by reference or for a way to decide a constraint, and it takes a request of any size.
It meets a demand for a runtime by its row's wire number alone (`WorkerRow.wire_number`).

These things differ there from a gateway's own process (section 8.2).
The rule, the order and the named prefill are open under rule 6.
The booking at a dispatch and the refusal of a decode call stand only behind a frame that states its later decode.
The crate's placing call states it (section 11), for a pair that names its worker too, so the booking at a dispatch stands for such a request.
A handle its host asks by itself states its request's own word the same way (`DecisionGuard::asked`), over a session of protocol 2 or later.
That refusal stands with the decode call.
The crate's placing call makes it over a link (section 11), and such a handle makes it by its own call (`DecisionGuard::asked_decode`).

- **The route's rule is not asked.**
  It is the gateway's own code and no frame states it yet, so the number counts a worker that rule refuses.
  It ends when the rule crosses as section 11 plans it, and the count passes over the workers it refuses **[planned]**.

- **The order is the controller's list.**
  The number counts in the order the workers registered with the controller (10.2), and a gateway's own process counts in the order of its own list.
  It ends when a gateway under a controller follows the controller's list and keeps its order (section 11) **[planned]**.

- **A named prefill at its admission limit is not waited for.**
  A gateway's own process can wait for it (section 8.2).
  A controller keeps no gate: its count takes the prefill, and the gateway finds the limit.
  It ends when a controller keeps a pair's admission **[planned]**.

- **A later decode is booked at its dispatch.**
  A gateway's own process books the decode a pair names with its prefill.
  A controller files it chosen, as the contract has a later decode, and books it where a dispatch names it.

- **A decode call is refused whatever the first decision counted.**
  Where the first decision held no decode to the number (no prefill was counted or opened the pair, or every decode stood over its thresholds), a gateway's own process asks the decode again as any pair's.
  A controller refuses the call, and the gateway sends the first decision's decode.
  This is a named limit and no cure is planned: the lease on file keeps no word of what its first decision counted.

A gateway that decides by itself for lack of an answer (decision 6) counts over its own list by its own rule, so it can reach another worker than the controller's count reaches.

### 10.2 As designed **[partly]**

Rule 2 and rule 3 apply to the controller as they do to the gateway: one set of worker data, in the worker crate's structures, and the one engine.

| Data | On main | As designed |
|---|---|---|
| workers | records in the store, and worker objects kept in step with them | worker objects in a worker-crate registry; beside each, the code that keeps the objects holds what a registration stated and the object does not hold as stated (10.3); the membership log that watchers and standbys read stays |
| lists | a single request's decision reads the registry's published list of the model's single workers, a pair's, at its prefill and at its decode call, the lists of its two sides, an encode request's those two and its encoders', and a prefill or a decode request that stands alone the list of its own phase's workers | the registry's published lists by role and protocol, with the engine's value beside each (decision 10) |
| health | the worker crate's health checker over the worker objects, on the leader; each outcome moves the object, the store's record is told the status that stands, and a decision reads the object's | the same checker; a decision reads the object's own status; a gateway's veto on a worker stays in the store |
| loads | the worker crate's load monitor over the worker objects, while the replica leads, fed by its polls and by the load records on the workers' streams: a decision is given its snapshot where the document reads reports and keeps none, and reads the overload verdict on the object; the crate's own poller runs no more, and the store holds no load table | the worker crate's load monitor, publishing `LoadSnapshot` (decision 10). Every worker is judged by the thresholds its object states, so the loads of every worker the controller dials are read: no new cost against classic as it runs by default, whose gateway hands each worker of an engine the same two defaults and an external worker none at its registration, as a controller's objects state them. A gateway started with `--disable-load-monitoring` polls by need, and this monitor polls every group |
| cache events | an index in the worker host's KV tables, which a decision reads through the engine's two index traits | the kv-index crate's index, filled by the worker crate's collector |
| sessions | the engine's session table for a single request, one for the store's life | the engine's session table |
| leases | the store's lease tables, in memory, one for each deciding thread | stay: a controller must remember what it issued to gateways |
| decisions | a single request, a pair at its prefill, its decode call, an encode request that carries its items, and a prefill or a decode request that stands alone: `InProcess` over the registry's lists; a frame of the encode phase that does not state `DecideRequest.encode`, and a decode request that names no lease under a pair plan: none, the request is answered `Busy` | `InProcess::decide_without_lease` over the registry's lists, and `decide_encode_without_lease` over an encode request's three |
| discovery | the discovery crate through its host interface, registering and removing through the worker crate's job queue while the replica leads; behind a feature the image builds; a found worker is called with the worker key of the replica's start, which no row holds: every replica is started with it and hands it to the object of each row a discovery made | the same; a gateway's way to a worker's key is open (section 11) |

**Who sends a worker's data.**
Nothing changes for a worker.
It pushes its load records and its cache events on the stream its host opens (section 4.3), and here the host is the controller.
The controller runs the worker crate's collector and load monitor over its own worker objects, as a gateway does in classic.
A gateway under a controller opens no such stream (section 11).
On main the controller already opens the workers' streams with that collector, on every replica, and runs that load monitor while it leads.
The load records on the streams are handed to that monitor while the replica leads, and a standby drops them.
A gRPC worker that is not indexed streams its load records alone: the leader reads its load from that stream, and polls it only while its records are not fresh.
A worker that refuses that stream has none, and the leader polls it at every interval.
A standby holds that stream too, so a take finds it open.

The contract has no call that would push the same data to a controller.

What leaves the crate with that switch: the store's copies of the worker data that a worker object holds, and the adapters that write worker state into the store.
The crate's own load poller has left.
Some facts of a worker are not carried to its worker object today, and some stand there in a narrower form than a registration states: 10.3 names them and where they are kept.

**The first step, on main.**
A single request's decision reads the model's single workers in the order they registered, where the store's copy was sorted by id.
It reads a worker's status, its breaker and its stalled bit on the worker object, and the count of requests in flight there, which the store steps for each lease on file.
A record made of a worker object states one protocol and no zone.
The asking gateway's reach, its wires and its standing vetoes are stated to the engine as places of the list.
A deciding thread keeps, in a bounded table of its own, which of a gateway's vetoes are on a list's workers, so a frame reads no veto on a worker of another list.
Where the gateway dials a worker of that list, and its frame hints a subset of 0 or states wires that no worker the gateway dials shares, the controller sheds the frame itself, with no endpoint under `subset-hint` or `wires`, and the engine is asked for no decision.
The store keeps one engine object for its life and puts each document it applies in force on it, by `InProcess::apply`, the call of a host that keeps one engine (section 8.1, step 6).
The session pins, the record of sent prompts and the stages of a profile whose name and text did not change stand, with what they hold, under the rules of section 5.1, and the members that stand are told to the stages built new alone.
A decision runs under the document of the world it read: the list's value it asks, its lease, the stages told that issue and its shadow's count are that document's, whatever document is applied meanwhile.
A word of a lease on file is told by the document in force at the word, which on a controller is the one its store's standing world holds.
The teller reads that document off a world and never off the engine object: the store's writer keeps a replaced world its reader still holds, so a telling frees no stage of a replaced document on its own thread, and a hold of the engine's own document has no such keeper.
Between the engine's turn of an apply and the publication of the apply's world the standing world still holds the document before, and a word said there is told by it: no lease of the new document exists before its world is published.
A lease issued under an earlier document is told to the stages kept that name its word and to the session table, which is the one its claim was made in, and a lease of a generation above the document in force to no stage.
A document a later one replaced is let go by a thread that writes the store, the one that applies or one that publishes, and by no deciding thread.
That engine runs no task of its own.
The store tells it each word of its membership, so the record forgets a worker that leaves, is replaced, serves a model no more or takes another role.
The engine's upkeep runs at each pass of the presence sweep, a tenth of the grace period: once a second, the period of the engine's own task in a gateway's process.
A sessions rule's cap reads a key's requests on the worker object too: the store steps that count for the lease of each keyed request on file, a single's on its worker and a pair's on each side's worker, with a sessions rule or with none, under the session's number written as text.
The object's count of keys with a request in flight follows the same leases.
A registration, a drain or a deregistration is on the worker objects when its call answers: a decision behind the acknowledgment reads the fleet the call left.
A controller that starts over standing rows holds their worker objects before it serves.

A standby's applied records are on its worker objects when its applier goes on to the next event.
A replica that takes the lead holds its last leader's last change in them at once.

### 10.3 The controller's worker data **[partly]**

One worker's data stands several times in a controller, whole or in part.
The membership log tells the data once more:

| Copy | Where | Read by |
|---|---|---|
| the worker record | the store's table of records (`store/memory.rs`) | the code that keeps the objects, among its reads: a record's status where a leader's log tells it, and a first copy, for the status the log told of each record; and the store itself, for its published copy and the membership log's event |
| the worker object | the worker-crate registry | the health checker, the follower of cache events, a decision, and a watcher's, a standby's and an operator's first copy |
| the remainder: 20 of the 26 facts and one bit of a twenty-first, with the record's id and revision | beside each worker object (`worker_host/remainder.rs`) | a decision, for the record's id, whether the worker takes images, its wire modes and from where it is reached. A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too, and for a record that states no descriptor the pairing facts its worker object derives of its labels. They read the prepared-input contract of the worker object alone. What the worker states for a request's hard demands is lent with the list, and a frame that states a demand is held to it. The follower of cache events asks here whether a worker's events are indexed: its signals stand here and its models on the object (`worker_host/kv_feed.rs:182`, through `Objects::row_of`) |
| the published copy: of a record its id alone, in a controller's list of the members and in a gateway's vetoes; with them the generation and the clock | the store | a decision, for its gateway's vetoes and to test its pick against the list of members; every other loader reads the generation; no row of a record stands in it and no request is decided over it. A pick's booking reads no copy: the lease's file asks the code that keeps the objects for the worker's count, and keeps the handle it is answered |
| the membership log's event | `service/replication/log.rs` | a watcher behind its first copy; a standby |

A leader's write of a record is decided over the worker object since step 1 below, and the table follows it.
The object leads a status too since step 3, and the table is told it.
The object leads a first copy's facts since the last part of step 2, and the log its statuses.
After the switch the object leads: a worker's data stands once, as its worker object with its remainder beside it, and the log still tells it.
The remainder is the copy that stays.

Step 4 below takes the table of records apart.
It has ended the second copy of the facts **[built]**.
The records themselves end later, with the published copy, whose list of members is written from them.
The published copy holds no row of a record, and a status change makes no publication.
A gateway's vetoes stand in it once a gateway, by worker id **[built]**: it holds no pool by model and role.
Its membership build is ended **[built]**: a join's write puts its worker's id into the list of members, and a leave's takes it out with the worker's vetoes, each in the world that write publishes.
A join and a leave are in force when the write answers.
No window holds a write back, and no call publishes, wakes or waits.

**What stands beside an object [built].**
`RowRemainder` (`worker_host/remainder.rs`) holds what a registration stated and the worker object does not hold as stated.
The code that keeps the objects writes one with every object it builds.
`Objects::row_of` gives a worker's whole record back from the object and its remainder, with no read of the store's table.
A decision reads the remainder's facts, among them the record's id, whether the worker takes images, its wire modes and from where it is reached.
A pair's classes read the worker's engine kind, as the worker crate reads a name it knows, and its pairing descriptor too.
A record that states no descriptor is read by what its worker object offers a partner: the pairing facts the object derives of the record's labels and engine kind, as a gateway reads them of its own worker.
A host that keeps worker objects reads the prepared-input contract of the worker object alone.
Where the object states none the worker has none, whatever its row's descriptor states.
So a descriptor can neither hide, replace nor outlive the contract its worker states.
A decode decided behind its prefill pairs by the class its prefill's worker has at that call.
So a pairing fact patched between the two can pair the held prefill with a decode that it could not pair with when it was sent.
A controller's lease keeps the revision of its prefill's row, as the pair's first decision read it, and a decode call that finds another takes no worker.
A gateway's page states no revision, so a lease that a new leader restores from one keeps none, and its decode call takes no worker either.
Either call is shed under `prefill-gone` with no stage asked, and the pair keeps its first decode.
A host's placement keeps the worker object that its first pick placed the prefill on.
Its decode call over a list that lends that object no more takes no worker either, and is shed the same way.
A host that asks a decode through a guard of its own hands no object, and that call finds the prefill by its id.
The controller's door lays no descriptor, since its log holds none, so a controller's workers pair by their labels; its reading of a worker's spec lays the pairing protocol and the KV connector the spec holds among those labels.
The controller's registration calls decide a write over a whole record read back (step 1 below).
Of the 26 facts a worker's record holds:

- Six stand on the object whole: the address, the role, the models, the labels, the cache block size and the bootstrap port.
  So does the status.
  The remainder holds one of the six too, the models as the record stated them.
  A gateway's refresh of a worker's cards sets the object's and writes no record, and a write decides by the models the record stated.

- Nine stand twice, in a narrower form on the object and as stated in the remainder; of the engine's address the remainder holds one bit, whether a registration named one.
  The rank and the width share a line:

| Fact | On the object | What the object cannot say |
|---|---|---|
| the engine's address | the address the object dials, where that is not the worker's own | whether a registration named the worker's own address as its engine or named none |
| rank and width | a width above one, and a rank unless the worker is its engine whole | a width of one or of none, and a rank stated beside either |
| the wire modes | the one protocol the object speaks | the other protocols of the set |
| the engine's kind | the runtime the worker crate reads the name as | a name that crate does not know, and a known name as it was written |
| the health policy | the checks in whole seconds, each threshold at least one, off where the controller cannot dial the worker | a part of a second, a threshold of none, and the policy of a worker built with its checks off |
| the overload thresholds | where a program asks for them, as the controller's does, an engine's worker's own over the program's defaults, and its own alone for an external worker or while the document in force switches the defaults off | which of them an engine's worker stated |
| the drain window | the window in force | a window stated equal to the object's default, which reads back as none |
| the HTTP version | the version its host dials it by: HTTP/2 where the record states it and the host's own clients are built for HTTP/2 upstreams | what the worker answered where its host dials another way, and HTTP/1.1 apart from none found |

- Eleven are not carried to the worker object: the incarnation, the zone, the pairing facts, the encode offer, vision, the admission window, the priority, from where the worker is reached, how its signals arrive, the demand facts and the number a controller told of its runtime and transport.
  The remainder holds the eleven, with the record's id and revision, who registered it and when.

Five of the eleven have a place of the object's own that a record does not fill.
The object's priority is unsigned where a record's is signed.
The object derives its pairing facts when it is built, and its admission window too, from a label.
Its cards state context windows of their own, and its `mm_processor` label states how it processes media by reference: both are demand facts.
Its `supports_vision` label states whether it takes images.

Of the five a found worker's row takes the last two.
It takes the widest window its cards state, where it is dialed over gRPC and every card states one above 0.
It takes whether the worker processes media by reference, and whether by the gateway's own pipeline, of the worker's runtime, its wire and its `mm_processor` label.
It takes the image bit of the `supports_vision` label: no images where the label says `false`, images for any other value and for no label.

A fact leaves the remainder when the worker object gets a field that holds it as stated (decision 10).

**Behind the switch [partly].**
Four steps, each small:

1. **[built]** A leader's write of a record (a registration, a patch, a removal) is decided over the worker objects, by the code that keeps them, in one turn of its own behind the door's.
   It reads the record back from the object that stands, decides by the registration rule, builds the object of the record the change leaves, tells the store the decided change, and puts the object in the registry.
   So the object stands when the write returns.
   A removal tells the store first too, and takes the object out behind the store's yes.
   Behind that yes, until the object's end, the lists still lend the worker, and its count reads zero.
   The code that keeps the objects counts the write for that moment.
   A controller's decision that reads the count takes no worker that is no member of the store: under the world the write published it names the leaving worker on no target.
   A decision that reads no count, as a host's own does, can still pick it.
   A controller's decision files no lease for a side it issues on a worker whose slot neither its world nor the store's lookup names.
   Where nothing else ended the decision, the request leaves as `Busy` with no reason, which the contract has its gateway decide.

   The table of records follows on a leader as it does on a standby, by one body.
   The membership log is told the record the write handed that body, ahead of the table's write, and the event of such a write tells no record read from the table.
   The revision an event tells is the keeper's, of the write that made the record.

   The record before a write is handed too: the record a change in place is laid over, a removal's record, and the old life that a key's next life replaces.
   The store keeps no record of a member its keeper writes **[built]**.
   It reads the handed record, and holds it to the member's key and revision: the key stands in the store's index, the revision in the member's entry.
   A record a write takes out is told as the keeper read it back, in the status the log last told of the record.
   A standby's applier hands the record before its applied change the same way, read back from the object.

   The table still gives an event three things:

   - The first is the status the log last told of a record.
     A handed record is told in it, and a status event names it as the status its record left.
     It is the log's own word, which the member's entry holds for the log, beside the revision its record stands at.

   - The second is for a change that a host hands the store itself through `MemoryStore::follow`: the record before it, and the models of a status.
     No product code calls it.
     The store keeps the records that call lays, and those of a snapshot laid through `MemoryStore::restore_from` or `MemoryStore::watch_from`, and reads them back.
     A host that keeps its records hands that record with the change (`MemoryStore::follow_handed`).
     The store keeps none of them, and gives such a write its status alone.

   - The third is the record before a standby's applied change, and the models of a status it applies, where that record has no object: a record the store kept, written around the keeper.

   A member that the keeper or `MemoryStore::follow_handed` wrote takes no change through `MemoryStore::follow`: the store kept no record of it, and the change is not written.
   A status of it by that call is written where the store tells no log, and not where it tells one.
   A snapshot through the two public calls that drops it files nothing of it, and its key's session pins leave at once.
   Where such a snapshot holds its key again under a new id, the key's session pins leave as well: the store kept no record to tell the worker by.

   The instant a record changed in place was admitted at, and the kind of a change in place, are read off the record before: a resize is told where its width differs from the laid record's, whatever kind the writer handed.

   A status event holds no record.
   It names the models its writer handed, or the table's record's where it handed none.
   They are the one fact a reader of a status reads, for a watch that asked for some.
   A leader's keeper hands them off the worker object, under the hold that reads the status, and a standby's applier in its turn **[built]**.
   A watch that a synced standby serves reads those entries, and so does a watch of the leader it becomes.

   The store keeps no record to hold the handed models against.
   In a controller they can differ from a cut's record in one window: a cut is laid in two steps, the store's restore and then its objects, in one turn of the keeper.
   A keeper's own status write takes no turn, so it can fall between the two.
   It then names the standing object's models, where the cut's record is another history's under the same id and revision.

   A second writer is the other way to such a difference: of an object's facts, as said below, or of the table around the keeper.

   Two more reads in that body reach no event: the test whether a key's next life is the same worker, for its session pins, and the models a registration takes its worker off, which the stages are told.
   Both read the record before, by the models that record stated.
   The remainder keeps those beside the object, since a gateway's refresh sets the object's own.

   In a controller the code that keeps the objects alone writes a worker object's own facts, so the record a change in place writes to the table is the object's record read back whole, less its status: the member's entry keeps the log's, and the object's is told behind the write.
   A second writer of an object's facts in a controller would break that, as a gateway's refresh of a worker's models is one in a gateway.

   The locks in their order: the door's turn, the keeper's turn, the store's membership lock, and no lock of the store over a write of the registry.
   The store takes a decided change only where the record it was decided over still stands at the revision the keeper read, tested under the membership lock: a write that landed between the two is never written over, and the keeper reads no record behind the refusal.

   A first copy is cut from the objects in the keeper's turn, the last part of step 2.
   Since step 3 a status is the object's word: a drain and a connect signal write the object and tell the table, a key's next life starts in the status its worker object stood in, and a call's answer waits on no follow.

   A change the store refuses lays nothing new: a refused write reads no record of the store, and a refused removal leaves its object as it stood.
   A record with no object waits for a cut laid whole, and its key's registration through the keeper is refused until then.
   It is one a store took as a decided change around the keeper, or one the store took and the registry did not get.
   A standby and a watcher also lay it at the next event that tells its record and that the store takes.
   The store takes that event where it kept the record: one written around the keeper.
   Of one the registry did not get it kept none.
   A change over it comes with no record and does not fit, and its follower starts again from a cut.

   Where a removal unwinds, in the store's write or behind it, and the store holds the record no more, the code that keeps the objects runs the object's end, a second time where it had begun.
   A fault of that run stops there, and its payload is released.
   Once that release returns, the caught unwinding is resumed.

   A change that moves a fact the object holds builds the object again: the new object takes the standing one's place under its id, with its running state, as the code that keeps the objects does today for a record that changed.
2. A standby applies the leader's events to its own worker objects **[built]**.
   A call reads the record that stands from the worker objects **[built]**.
   A gateway's watcher hands its watch's events to its own worker objects **[built]**.
   A watcher's, a standby's and an operator's first copy is cut from the objects and their remainders, with the status the log last told of each record **[built]**.

3. No health outcome is judged over a record.
   It moves the worker object, whose status leads, and the record is told the status that stands, for the log and a first copy **[built]**.
   A connect signal and a drain are written the same way **[built]**.
   The store's own machine for a health outcome is deleted **[built]**.
   A decision reads the object's status, as a single request's does on main.

4. The table of records is taken apart in removals.
   The second copy of the facts, the two conversions between a record and an object, and the task that follows the table are deleted.
   The removals come in this order.

   First the store's log of its changes **[built]**, then a cut's read back **[built]** and the store's own write entries **[built]**.
   Then its read entries with its own cut **[built]**: the reads by a key, of all records and of one record by its id are deleted with that cut.
   A host reads a record, and cuts a first copy, off the code that keeps the objects.
   A host that keeps none reads no record of the store.
   Last come the store's reads of the record before a write **[built]**: of a member its keeper writes the store keeps a revision and a status, and no record.
   A record that `MemoryStore::follow` or a public snapshot call lays stays in the store, for that call's next change.
   No product code lays one.
   The members' entries stay for the published copy's list of members, and go with that copy.

   The task is deleted **[built]**: the calls a record is written by are public, a host of the worker objects writes through them, and a served controller hands the code that keeps its objects.
   A record a store took as a decided change around the keeper gets its object where a cut is laid whole.
   A standby and a watcher also lay it at the next event that tells it.
   No task lays it.

   No turn that takes the controller's own store starts with a read of its table **[built]**: a write call decides over the object that stands, a call's read and a first copy read the objects, and a standby's applier lays its leader's event.
   A turn of the keeper's own reads no log of the store's changes **[built]**: a refused write reads no record, and a cut laid whole lays the cut's own records, then reads the status the table holds for each.
   No host follows the store **[built]**.

   The second copy of the facts is deleted **[built]**.
   The code that keeps the objects holds a cut's record against the record read back off its object and its remainder.
   Models set on an object since its build read back as set, so a cut whose record states others builds the object again.

**One rule for a registration's write [built].**
What a registration makes of the record under its address is one function beside the other membership rules (`WorkerRow::laid_over`, `store/membership.rs`): from the record that stands and the facts stated, the change and the record it leaves.
The code that keeps the worker objects decides by it, over the record read back from an object (step 1).
The store writes the decided change by the one body a standby's applier writes a leader's change by (`MemoryStore::decided`).
The store's own write, which decided by the rule over the table's record, is deleted.

**A standby's events through the worker objects [built].**
A standby's applier hands each membership event of its leader's log, and each restore, to the code that keeps the worker objects (the first part of step 2).
For an event with a record that code builds the object, hands the store the event at its place in the log, and puts the object in the registry where the store took the event.
A removal's object leaves the registry where the store took the removal.
A record changed in place keeps the instant it was admitted at.
A status the leader tells is written to the table and laid on the object in the same turn.
A restore is the store's restore and the lay of the cut's own records in one turn of that code.
No record of the table is read back to lay an object: each record's told status alone is read, by a read of the store's that copies no record.
A record of a watch's snapshot whose object stands keeps the instant it was admitted at: that code states it before the store takes the snapshot.
A first copy is cut from the objects, by the last part of step 2.

**A call reads the worker objects [built].**
A registration call reads the record that stands before it writes: the record under an address, the record under an id, and an engine's records.
It reads them back from the worker objects (the second part of step 2), in the turn of the code that keeps them.
So a call's test and the write behind it read the record from one copy, and a call that waited behind another writer reads what that writer left.
A record read this way carries the status its worker object states (step 3).
An engine's records are found by the list of ranks kept beside the objects, where the store passed over every record under the membership lock: that read of the table is deleted.

**A first copy from the worker objects [built].**
What a watcher starts from, what a standby is restored from and what an operator reads are cut from the worker objects and their remainders (the last part of step 2), in the turn of the code that keeps them.
Every writer of a record's facts holds that turn from its decision to the log's telling.
The store's own entries for a registration, a patch and a removal are deleted.
A decided change handed to a store around that code takes no such turn: no product code hands one so.

A copy reads the log's place and the store's epoch in one hold, and no record of the table.
So a copy holds each record the log told at the copy's place, and none it did not, beside every writer that holds the turn.
A record the store took and the registry did not get is in no copy until it is laid (step 1).
One a store took as a decided change around that code is laid where a cut is laid whole.
A standby and a watcher also lay it at the next event that tells it.

A copy's statuses are the ones the log last told at its place, and not the objects': an object can stand one tell ahead of the log.
The store keeps what the log last told of each record's status, beside its epoch.
A copy reads the log's place, the epoch and those statuses in one hold of the membership lock, which it holds for one status a record and for no record.
A copy takes no object's lock.

Three writes move the log's place outside the keeper's turn, and a copy stays whole beside each: a status tell changes no fact, and a generation's apply and a term's start change no record.

The told status has seven readers: the next status event, for the status a record moved from, the event of a record changed in place, which carries it, the event of a record a write takes out, which is told in it where its writer handed the record, a first copy, a tell the store refused, whose object takes it back, and a standby's applier or a watcher, which lays it on the object.
The seventh is a status event the store follows: it is written only where its record stands in the status the event left.
No decision reads it.
An operator's read of a few records is read as a first copy is cut, in the keeper's turn and with each record's told status, and the store's own read for it is deleted.
The store's own cut of its table is deleted too.
The cases read the table by a road of their own, which ends with step 4.

**A watcher's events through the worker objects [built].**
A gateway's watcher hands each event of a controller's worker watch, and the watch's first copy at its last page, to the code that keeps the gateway's worker objects (the third part of step 2), as a standby's applier does.
So the object of a record stands when the event that told it returns, and the host of the watcher follows nothing behind the watch.
A first copy keeps the object of a record that stands through it.
The store's two entries for a watcher, a told change and a first copy, have no caller in the product but that code.
A told status goes by a door of its own, which the first entry hands it to and that code calls directly.

**A record another gateway alone reaches [built].**
A watch tells every record, also one that names another gateway as the one that dials it.
A watcher on a link tells that code its gateway's own key first, from the session's welcome.
Such a record then stays in the copy with no worker object in the gateway's registry, so the gateway's own engine places no request there.

**An object's status leads [built].**
On the replica that leads, a status is written on the worker object and the store is told it (the first part of step 3).
A probe's outcome goes to the worker registry's own health machine, which moves the object.
The code that keeps the objects then tells the store the status that stands, under the object's own lock, through one entry that asks the writer's lead under the membership lock.
A move the store takes no word of is taken back in that same turn of the object's lock: the object takes the status its record holds or, where no record stands for it, the status it left.

A registration call's connect signal and its drain go through that entry too, with the word of the call's term.
The store is told first, and the object moves where the store took the status.
The store tells the journal first, with the call's term.
The journal compares that term in the same turn of its lock that stamps the event.
Where the log has left the term, it takes no event, and the store moves nothing.

A call's write of a record goes with the call's term too: a registration's write, a patch and a removal.
The store tells the journal first and moves its tables behind the journal's yes.
Where the log has left the term, nothing moves, and the call answers that the replica does not lead that term.
A removal's object leaves the registry behind the store's yes, so a removal that is refused leaves the object as it stood: the same object, under the same id.

A probe's verdict, a health driver's connect signal and the settle behind an overload switch name no term.
Each writer's lead is asked last under the membership lock.
The journal stamps the status behind that ask, with the term its store leads then or with none.

The log's term is as fresh as the election's last word to it.
A call whose term ended while its write waited writes no status, and its drain answers that the replica does not lead that term.
A connect signal that was not written is sent again by an upsert of the same registration.
Equal facts write no record.
The signal goes with the word of that call's own term, to a worker whose checks are off and which is neither ready nor draining.

The replica's own registration sends that signal too, in the turn of its write and under its term, for each record the write registered and for a URL's next life, checked or not.
Its job dialed the worker and read its models, as a gateway's registration does before it turns its worker ready.
So a found worker is ready at its registration's end, and the probes judge it from there.
A record the write left or changed in place keeps its status, and a worker of the host-local wire waits for its handshake.
A control call's record with its checks on was dialed by nobody: it is pending until a probe passes.

A replica whose first take finds no record in its store leads a list that nobody has proven: its registrations are still to come, and a record may wait for its probes.
The store holds one word for that list, said at the take ahead of the term's rise, and the word goes one way.
The list is unproven from that take.
It is proven once a record stands, none is pending, and no record and no status has been written for 5 seconds: the task that wakes the worker watch's streams looks once a second while the word stands.
It is proven 120 seconds after the take whatever the records read, and each reader holds the word to that bound itself.
A first take over a record leaves the list proven: a standby holds its leader's records and their statuses.
A later take of the replica turns nothing.
A leader that gives its lead up and takes it again, as one does where a gateway states a term floor above its term (section 5.3), proved no record by that: its list stays unproven for the rest of the first take's 120 seconds.
The leader does not know which registrations are still to come, so a worker registered behind the proof is told as an event.
Section 11 says what a gateway sees while the list is unproven.

The locks in their order: the object's own, then the store's membership lock.
No holder of the store's lock takes an object's, and no decision takes one.

From the table to an object there are two ways, each of a told status.
A standby's applier and a gateway's watcher lay each status their leader tells, the status of each record it tells, and each status of a first copy.
A tell the store refuses gives the object the status its record holds.

The code that keeps a controller's objects follows no log of its own store: if it did, two moves in a row could end with the object at the older one.
The store judges no health outcome: its own machine for one is deleted.

A lease keeps naming its worker by the record's id, never by a place in a list: a gateway reports on a lease later and across membership changes.

## 11. A gateway under a controller **[partly]**

One more option, `--grand-central-address HOST:PORT`, puts a gateway under a controller.
Then the controller finds the workers and decides; the gateway sends the requests.

```text
gateway                                           controller (leader)
   │── WatchWorkers ──────────────────────────────>│  worker list: addresses, roles, up or down
   │<──────────────── snapshot, then each change ──│
   │                                               │
   │── Session: hello ────────────────────────────>│
   │<──────────────── welcome ─────────────────────│
   │<──────────────── the policy document ─────────│
   │── Session: accepted, or refused ─────────────>│
   │                                               │
   │  for each request:                            │
   │── Decide: request facts ─────────────────────>│  InProcess::decide_without_lease over its own lists
   │<──────────────── decision and lease ──────────│
   │── (the gateway sends the request to the worker)
   │── Session: dispatched ───────────────────────>│
   │── Session: completed, or released ───────────>│
```

- The gateway keeps what is its own: the connections to the workers it dials, its circuit breakers, its in-flight counts and its rate limits.
  It runs no discovery, no health checker and no load monitor.

- A rate limiter is no part of this design: the gateway keeps its own.
  Its later home stands in the schema: the list `rate_limits` of an admission, which a document may write (section 14).
  The engine counts such a limit at a request's first decision, and one in `enforce` refuses a request over its budget there, decided with the placement.
  It stands on three things.
  A decision can already refuse a request, with a reason and a time to retry.
  A lease's events say when a request starts and ends.
  A request states its tenant to the engine (`PlaceRequest::tenant`), and a binding may match by it under a host whose catalog says it states one; the gateway states the key its own check of the caller resolves, by the key's fingerprint (`PlaceRequest::tenant_hash`).
  An admission is not the admission window of a pair's prefills, which stays the host's (section 8.2).

- About the workers, the controller tells a gateway only their list, on `WatchWorkers`: each worker's address, role, models and status, with the facts a decision reads of it.
  A gateway reads those facts in two places: where a route applies its own rule for a worker, and where it decides by itself because no answer came in time (both below).
  It is sent no load report and no cache event: that data goes to the controller alone (section 10.2).

- The gateway's side is the same four functions of section 9, made asynchronous: an answer from a controller is a round trip, so each route's call changes by that much.

- The request crosses in the contract's own form.
  The prompt crosses as hashes of its blocks, not as token ids or text.
  A route's own rule for a worker crosses as the ids of the workers the gateway excludes.
  So a controller matches a prompt by whole blocks.
  The stock controller's own tree of section 4.5 is keyed by those block hashes **[built]**: each block stands as its hash, one page of the tree, and the contract carries nothing more for it.
  The contract's own form is still open: it may yet hold token ids, or a word for a shorter key of a block.
  The controller's own design settles which.

- The gateway tells the controller what became of each request, on `Session`: its dispatch, then its completion with the outcome (status, time to first token, tokens in and out, the cached part of the tokens in, duration), or its release with a reason.
  For a request the controller placed, a completion or a release ends its lease, or the side of a pair's lease that it names.
  The leases on file are the controller's count of each worker's requests in flight, which every decision by load reads.
  A controller's stages also learn of the requests they placed from these reports (section 6).
  The completion of such a request is recorded on the served worker's circuit breaker, on the controller's worker object: failures in a row hold that worker back for every gateway.
  A request that the gateway placed by itself holds no lease on file, so it enters no count of requests in flight.
  It sends no dispatch: a dispatch names no worker (decision 6), and the controller holds no decision to read one against.
  Its completion names the worker that served it, under an id of the gateway's own.
  The crate's call tells it where the session stands and its queue has room, and drops it otherwise.
  The placement owes that completion until it is told.
  A gateway that keeps the sides of a placement that owes then keeps this one's, and the outcome its side reports is the one told.
  A controller records such a completion on that worker's circuit breaker too, where it holds the worker in the role the completion's side names and the breaker is closed.
  One session's failed completions of that kind are recorded one short of what opens the breaker.
  The gateway's regular HTTP router places a single request by that call.
  In process these tell the gateway's own engine the outcome: the regular HTTP router's typed and pass-through routes, the HTTP pair route, the multipart transcription route, and a single request and a pair on the gRPC wire (section 9.2).

- When no answer comes in time (no credit on the stream, a change of leader, the controller gone), the gateway decides by itself with the same engine, under the document the controller pushed, over the worker list it follows (decision 6).
  That list stops changing while the controller is gone.
  A request that holds a ticket of its controller's admission keeps the ticket there, and asks again.
  A first ask of a band that the document in force holds under `enforce` waits on a ticket of the gateway's own: the ticket keeps an ask that is still out, and a new frame leaves where none is.

- A controller that starts again holds no record of its run before.
  Its discovery registers its workers again, each ready at its registration's end (section 10.3).
  A gateway that followed the run before takes that list in place of the one it held once the list is proven (section 10.3), and not before.
  Until then the new leader holds the gateway's watch at its start, open and silent.
  From the first watch it holds so, it answers each ask `Busy` with no reason, and the gateway decides by itself over the list it kept, or holds the request, as where no answer comes in time.
  A watch that asks for a snapshot is not held.
  Nor is a watch of this run that fell behind the leader's log: it starts again at once, and the leader goes on deciding.
  A worker that a control call registered is gone until it is registered again.
  A synced standby that takes the lead holds the records and their statuses, and holds no watch.

- A controller that holds no document decides nothing: it has no source, its spec store is empty, or its start's document waits for its first lead.
  It answers each ask `Busy` with no reason, and the gateway decides the request by itself, under its own start's document.
  A request that holds a ticket asks again instead, and so does a first ask of a band that document holds, as above.
  A shed is a document's word, and such a controller sheds nothing.

- Open: where a gateway under a controller gets a worker's API key.
  The contract's worker entry has no field for one.

On main the controller's half is served (section 10.1): `Decide`, `Session` in part and `WatchWorkers`.
The gateway's half is built in part: the option, the worker list and the pushed document.
Under the option a gateway follows the controller's list into its own registry, and runs no discovery, no health checker and no load monitor.
The option needs `--grand-central on`, and is refused beside worker URLs, a discovery provider or a mesh.

The regular HTTP router asks the controller for a single request's worker: for a typed request, for one it streams through, for a multipart transcription and for a realtime session's set-up.
The gateway waits 5 ms for the answer: one constant, and no option.
An ask that states its controller's ticket waits as long as that ticket has left.
It takes the first of the answer's targets it can send to, and the request's dispatch and its end then go to the controller on `Session`, as the reports of the answer's lease.
Where no session stands, where no answer comes in time, or where none of the targets holds, the gateway's own engine decides the request over the followed list, under the document in force on that engine (the last one its controller pushed, else its start's).
A request that states its controller's ticket is an exception: with no answer it keeps the ticket, waits on it and asks again.
A first ask of a band that this document holds under `enforce` is another: it waits on a ticket of the gateway's own, which keeps an ask that is still out, and asks again where none is.
Decided so under a session that stands, the request tells the controller its end as above, and no dispatch.
With no session it tells nothing.
Every answer is placed by the route's own selection, handed the answer (`placement::OwnPlacer::select_single_of`), over the model's list as it stands behind the wait.
A transcription's route reads that list itself, and judges its refusal from the same read.

The gRPC routes ask for a single request's worker too, in their worker selection stage, at a first selection held to no runtime or transport.
The ask states the request's plain facts and no rule of the stage.
The stage's one selection then runs, handed the answer, and holds it to the stage's own rules over the pool as it stands behind the wait.

The HTTP pair router asks the controller for both workers of a pair, once, with the same wait.
The ask goes out ahead of the route's prefill admission, which selects under a lock and waits for nobody.
The answer is read as the pair arrives at that admission, over the pair index as it stands then and under the admission's read.
A refusal, by a shed or a queue, is the pair's answer there, and the pair takes no place in the queue.
A pick is placed where a target holds and its prefill has a slot.
The first target both of whose workers hold is taken, and each side's dispatch and end are reported.
No answer is held across the admission's wait.

Under a document that picks the decode after the prefill, the pair's ask states the later decode, and the answer comes under the prefill's lease alone.
Behind the prefill's answer the route asks the controller for that decode again: the decode call's two halves, with the same wait and under the body's own id.
The request goes to the decode the answer names, where the gateway's own object of it holds.
Where the call takes no decode, the decode the first answer named is sent.
A call that reaches the controller ahead of the prefill's dispatch report is refused, and that decode is booked at its send.
A pair the gateway's own engine placed goes the same road: the first half asks nothing, and the second is that engine's own call.

Where no target holds, the gateway's own engine decides the pair in the answer's placing.
Under a session that stands such a pair tells the controller each side's end, as a single request does.
A pair that must wait for a prefill's slot is the gateway's own too.
Its controller's pick is given up as a commit that failed, and the gateway's own engine decides the pair at the queue's head: that pair tells the controller nothing.
The admission hides its capacity from a pair that arrives while another waits, so no pick holds for such a pair.
While a queue stands, every pair the controller picks for is the gateway's own, and costs the controller one decision and one release.
The pair of the route's deep health probe is the gateway's own too.

The gRPC pair stage asks alike, for a first attempt and for a retry, held to one runtime and transport or to none.
It asks for both workers at once, ahead of its prefill admission, with the same wait.
The wait stands inside the time its queue bound leaves the pair.
The admission's first read places the answer.
A pair that must wait for a slot is the gateway's own, as on the HTTP pair router.

A gRPC pair's later decode is asked again too.
Behind the prefill's answer the gRPC route makes the call's two halves around the same wait, as the HTTP pair router does.
The call's frame states no runtime and no transport, though the pair's own ask states both for a pair held to one.
The route's rule holds each decode the answer names to the request it built.
The call states the body's own id: the pair stage and the encode stage of a gateway that runs an engine keep that id for it.
The gateway's own engine is stated the same id where it decides a gRPC pair's or an encode request's decode again, as on the HTTP pair router.

The gRPC encode stage asks the controller for an encode request that carries an item: its pair and each item's encoder in one ask, with the same wait.
The ask goes out ahead of the stage's prefill admission, as a pair's does, and the admission's first selection places the answer.
The route's own rules of a pair, the encoders' places and the gateway's vetoes cross in no frame of the ask: each is read where the answer is placed, and a pair the rules refuse is passed over.
A refusal, by a shed or a queue, is the request's answer, and the stage's classic lines name no gap behind it.
Where the gateway's own engine decided the request and placed nobody, the stage may ask that engine once more, as it does under no controller, and never the controller: a controller is asked once for a request's first decision.
A request that names a LoRA adapter, or asks for selected-token scores, is held to the one runtime that serves it, and is asked under that hold.
One that carries an item and names its worker is not asked: the gateway's own engine holds it to that worker.
A retry selects its pair alone, and is asked as a pair's retry is.
An encode request with no item is its pair alone: the stage asks the controller for it as the gRPC pair route asks for a pair, and the answer names no encoder.
A request with no item that names its worker is asked so too, and a pair the stage's own rules refuse is passed over.

An encode request's later decode is asked again as a gRPC pair's is.
Under a document that picks the decode after the prefill the request states its later decode, as its pair does, and the answer comes under the prefill's lease alone.
Behind the prefill's answer the encode stage's dispatch makes the same call's two halves.
The call names that lease, and states no item and the body's own id.
The request goes to the decode the answer names, where the route's rule holds it, and the encoders the first answer named stand.
A request whose decode is held to the workers that take images, or whose demand its encoders split, states no later decode and makes no call.
A decode the gateway's own engine placed asks the controller nothing: the call's first half states nothing, and its second is that engine's own call.

No other request is asked yet: the pair router's token count is decided by the gateway's own engine.

A realtime session's set-up is asked as a `single` request of its model, by the regular HTTP router, with the same wait.
It states its caller for the ask and for the placing of its answer, as a typed request does.
The ask states the route's rule as the set-up's one hard demand, a worker that takes a realtime session (`Demands.realtime`).
The controller then picks among the `single` workers of the model that advertise the `realtime` label, and sheds a model that has none under `realtime`.
It reads that of the worker's object, by the worker crate's own test of the registration's labels: no field of a registration's block states it.
A controller built before the demand reads none of it and picks among every `single` worker of the model, so the route's rule still holds the answer.
Where the answer is placed, the gateway takes the first of its targets that advertises the `realtime` label: the pick, or one of its alternates, and the dispatch names the target taken.
An answer none of whose targets advertises the label is given up as a commit that failed, and the gateway's own engine decides among the workers that advertise it: such a set-up costs the controller one decision and one release.
The gateway's own engine is handed no demand: the route's rule holds a set-up it decides, with no controller and behind the wait for one.
A shed or a queue is the set-up's answer, where the gateway's own engine placed it before the set-up was asked.
The gateway judges the refusal's kind by its own pool, as it does a typed request's.
The lease is dispatched at the set-up, where the session's load guard is made, and ends where the handle falls, with no outcome: it stands on the controller's file for the session's time.
A session whose gateway the controller let go, or whose leader changed, runs on uncounted until the gateway's next hello.
The link holds the session's lease as it holds every single lease.
So that hello's pages list it as dispatched on its worker, and a controller that offers protocol 3 holds it again from its welcome on.
The set-up writes no row of the gateway's selection metric, whoever decides it.
It is issued no session id under any spec: its ask states none as its key, and the controller pins none for it.

On the gRPC routes a request held to one runtime and transport is asked too: every retry there, and a first attempt that names an adapter or asks for token scoring.
Such a request states its hold as a number the gateway gives each worker of its own lists (`Demands::runtime`).
That number is the gateway's own, and a controller's rows do not bear it.
A controller numbers each row itself, by its runtime over its transport, and tells that number beside the row (`WorkerRow.wire_number`).
It reads a row whose registration stated a runtime (`DemandFacts::runtime`) by that stated number, and every other row by its own.

The gateway's client asks under the number its controller reads the held workers' rows by, and the frame states that number as the request's demand.
The answer is placed only on a worker of the request's own hold.
Nothing is asked where the held workers are read by no one number: a held worker of no told row, a row told with no number, or held workers under two numbers.
Nor is anything asked where another worker of the list bears the same registered number, or where the list holds no worker of the request's hold at all.
The gateway's own engine decides such a request.
A pair or an encode request so held is asked the same way, and so is the retry of either.
Its frame demands the one number the controller reads the held workers by in every list it reads for the request.
Those lists are a pair's two, an encode request's encoders too where it states a key, and the decode list at a decode call.
The call asks nobody where two of those lists are read by two numbers, and it places an answer only on workers of the hold on every side.
A decode asked again, a pair's or an encode request's, states no hold.
Its call states no such number, so the controller refuses nothing for it, and the route's own rule holds the answer to the pair's runtime.

A target the gateway passes over for its own circuit breaker says the gateway's veto of that worker on `Session`.
The veto is of the breaker's kind and stands for what is left of the breaker's open window.
The controller then answers that gateway the worker no more while the veto stands, and answers every other gateway as before.
The veto ends by its length, with its session, or by the gateway's lift.
A status the controller tells is laid on the gateway's own object by the task that follows the watch, and a status that turns ready puts an open breaker on trial ahead of its window.
Behind each event of a worker it lays, and behind a snapshot, that task lifts the veto of a worker whose breaker lets a request through again: the lift follows the breaker, not the status.
The gateway says no veto of the liveness kind: under a controller it runs no liveness sweep.

The veto is said only where another worker stands: one the controller can still answer this gateway.
It is ready by its status, the gateway dials it, it states every wire the refused worker states, and it bears no veto of this gateway.
Who dials a worker and the wires it states are read by the controller's own rule of a gateway's view.

The list the target was found in is read.
For a worker of several models, so are each model's workers of its role.
A worker the veto would leave alone says nothing.
The controller answers it on, and the gateway passes it over as before.

The veto is counted and said under one session.
The welcome of the session that stands names the gateway those workers are counted for, and the veto goes out on that session alone.
A link dialed again meanwhile says nothing, since its next welcome can name another gateway.
Such a veto ends with its session too.
The next hello lists no veto of the breaker's kind, which lifts each at the controller for the gateway the next welcome names.
Under another name the controller keeps the old name's until they end, or until that name's grace period ends with no new hello.
A window still open says its veto again at its next target passed over.

A controller sheds a request all of whose workers its gateway vetoed, and the gateway takes that shed for the request's answer.
So no veto empties a list by itself.
A list can still go empty under a veto that stands: its other workers leave, turn not ready, or go behind the controller's own breaker.
The controller then sheds that gateway's requests of the list until the veto ends or is lifted.

A breaker that lets a request through with nothing told of its worker leaves the veto standing to the window's end.
Until then the controller sheds a request that the refused worker alone can take, where the gateway's own engine would place it.
For the gateway that is a request whose binding holds it to labels that worker alone carries.
A host that states a demand on a frame meets it by the demand too.

The controller pushes its document on `Session` behind every welcome where it holds one, and at each generation that enters.
Each push takes the pass every document takes, and goes in force on the gateway's own engine under that engine's next number.
A push the pass refuses is answered in the refusal's words, and the document in force stays.
A session dialed again is pushed the document again.
Where the engine runs those bytes already, by their digest, the push is answered taken and nothing is applied.

One reader takes the pushes, for the life of the gateway.
A reader that ends by itself says so in one error line and is not started again: the document in force then stays until the gateway starts again.

At its shutdown the gateway leaves its controller behind the drain, so the worker list is followed while the requests in flight end, and each of them reports its end first.
The gateway then lets go of the link its requests ask through: a request behind the leave is decided by the gateway's own engine.
The reader and the keeper of the link end and are waited for, and the session ends there: the controller reads its end at the shutdown.
A request the drain gave up keeps its own clone of the link until its last word, and the session with it.

Two words a gateway's routes read of a document follow each push that goes in force: a pair's `pairing` and the overload block's `shed_when_all_vetoed`.
They are written behind the engine's apply, the pairing first, so one request decided between can read the new document beside a word of the one before.
Each is the pushed document's alone: a document with no pair plan, and a binding with no block, say the document's defaults, and the gateway's own options (`--pd-pairing-mode`, `--worker-overload-shed`) are read no more.
Until the first push the two are the start's.
A route derives a pair's classes under the pairing it reads at the request, and a membership keeps the classes of each mode apart.
A pair the controller answers is held to those classes too.

A start refuses a document whose bindings differ on an overload word, and one whose block is on while the gateway has no threshold.
A push holds neither refusal: such a document goes in force.
Where its bindings differ on the shed word the routes steer, and one warning line a push names the first binding that differs.
The engine still sheds by each binding's own word, so no request is refused against its binding: a binding that sheds loses the routes' re-check of the chosen worker alone.
The shed word reaches no request today.
Under a controller the gateway polls no load and builds a followed worker with no overload threshold, so it judges none overloaded, and the block's `enabled` has no reader there.

A pushed document is not made from the gateway's own settings, and it is checked over the start's table.
That table says the gateway asks a single request at the `single` phase alone.
So the check refuses a shadow profile on a single request's binding whose match leaves the `single` phase out: the gateway would load it and never run it.
A push of such a document is refused in a start's words.
The gateway's own engine keeps the document it ran, and the controller decides under the new one, until it pushes a document the gateway takes.
The controller logs the refusal, and its spec read call lists it.

Three things a label's document cannot do are met behind a push's apply.
A push can write a model's `index` entry anew.
The trees of a size and a cadence that the document names no more are let go, with their timers.
Where another model still takes that size and cadence, its trees stay, and the trees of the model that left are emptied.
A model that goes back to numbers it had starts from an empty tree.
A push can state another block size (`view.block_size`).
The page of the trees the gateway lends its engine is the block size of the document in force, so it moves with such a push, whatever the document reads.
The trees of the page before are let go whole, a model's token tree and its string tree, and each model starts from an empty tree of the pushed size.
A spec of the size in force moves nothing.
And a push can start a sample (`explain.sample`), and end one.
A gateway under a controller restates a request's id on the request while the document in force keeps a sample, so a decision kept behind such a push stands under the id the response shows.
While the document keeps none and issues no session id, a client's own value under that header stays as it came.
A request that crossed the gateway's edge ahead of a push is decided with what stood under the header then.

The gateway states one name to its controller, made once at the start: its host's name, a dash and its listen port, as `gateway-7c9f4-30000`.
With no `HOSTNAME`, under port 0, or where the whole is no name a controller takes, it states a random one.
Two gateways that state one name end each other's session in turn, each with `ABORTED`, "a newer session of this gateway took this one's place".
That is one host name and one port on two machines, or on two processes of one host that overlap.
Each gateway's retry warning says so, with its name.
No option names a gateway.

The list is the controller's.
Under the option the gateway's admin routes refuse a worker write: `POST`, `PUT`, `PATCH` and `DELETE` on `/workers` answer 409 `WORKER_CONTROLLER_OWNED`.
It polls no worker's load, so `GET /loads` and its alias `GET /get_loads` answer 409 `LOADS_CONTROLLER_OWNED` in the same body.
Its `/readiness` is not ready before the follower has taken the controller's first list whole.
From then readiness is the registry's answer, also while the controller is away.
A gRPC worker of the list gets its model's tokenizer as a mesh peer's worker does.
The task on the registry's events submits the load, from the row's labels or the gateway's own tokenizer path.
The gateway opens no cache-event stream to such a worker: a registration's steps open one, and the list does not.
Under `cache_aware` the engine then reads only the prefixes this gateway sent it.

The dial is plain by default.
Under a root file (`--grand-central-ca-cert-path`) it is TLS and never plain: the gateway trusts that root alone and holds the controller's certificate to the address's host.
Its start reads the file as the dial does, by the crate's own call (`PemFile::check_as_root`).
A file it cannot read, one with a block that does not decode, or one that holds no certificate refuses the start.
Of the list itself one thing is not built: the gateway presents no certificate of its own.
Under mutual TLS the contract holds the name to the certificate's subject, and the change that brings the gateway's certificate settles the name there.

A followed worker's breaker takes the gateway's own settings, as the breaker of a worker the gateway registers does: the four breaker options, their defaults where none is stated, and the switch that turns the breaker off.
The gateway hands them to the holder of worker objects (`Objects::with_circuit_breaker`), and each object is built with them.
A row states no breaker settings of its own, so every followed worker takes the same.
An object laid in a standing object's place keeps that object's breaker.
The controller keeps a breaker of its own for each worker, on the worker crate's default, and no option of a gateway reaches it.
So two breakers judge one worker, the gateway's and the controller's, each by its own numbers.

A followed HTTP worker is dialed with a client of the gateway's settings, as a worker the gateway registers is: its request timeout, the idle timeout of a pooled connection and its private CAs.
For its followed workers the gateway makes a second client cache, of those settings and with no client certificate, and hands it to the holder of worker objects (`Objects::with_http_clients`): each object that dials over HTTP takes its client there.
One thing of that client is not built: the gateway presents no client certificate to a followed worker and gives it no key, since it did not write the list.
Under `--upstream-http2` a followed worker on a clear-text URL is dialed over HTTP/2 where its record states that it answered HTTP/2.
The controller's own registration probes for the version where the worker's address states `http://`, and the list tells it (`WorkerRow.http_version`).
The gateway probes none, and a record that states no HTTP/2 is dialed over HTTP/1.1: a control call's, and one found by an address with no scheme.

The crate holds the gateway's call for a single request (`InProcess::place_asked`, then `Asked::place`).
It stands in two halves around the wait, because a `PlaceRequest` is not `Send`: the gateway states its request once for each half.
One call asks the controller once.
The route's own rule is asked of the answer's targets and crosses in no frame yet: where none of them can be sent to, the answer's lease is released and the gateway's own engine decides.
An answer held past its lease's dispatch deadline is not placed either: the lease is released as abandoned, and the gateway's own engine decides.
A pair is asked at its prefill.
Where the gateway's document picks the decode behind the prefill and the request asks its decode again, the pair's frame states the later decode over a session of protocol 2 or later: the controller issues the prefill alone and books the decode at its send.
Any other pair is asked for both sides at once.
The decode call stands in two halves too (`Placement::decode_asked`, then `Placement::decode_placed`, the same on a pair's decode side, and the two doors of an answer that keeps that side: `Placed::decode_asked`, `Placed::decode_placed`).
Its frame goes over a session of protocol 2 or later alone, which the link holds as it queues the frame.
Where the frame left unanswered, or none of the answer's decodes can be sent to, the first decision's decode is sent and counted by nobody.
So it is where the answer is past its dispatch deadline at the second half: its side is released as abandoned.
What the gateway states beside a pair's lists crosses in no frame either, and is read of the answer's targets the same way: the places a side may take, the gateway's vetoes, its pair classes and its admission.
An encode request is its pair's one ask and states its items.
Each item's encoder is read against the gateway's own word of its encoders the same way.
Where that word or the classes of its prefills are of another length than their list, a request with items is not asked.
The gateway's own engine declines it, as with no controller.
An answer to one whose lists turned so across the wait is given up, whatever it says.
No frame of an encode request states the number a request names its worker by: the gateway's own engine decides such a request.
The gateway reads why no answer came, ahead of the second half (`Asked::unavailable`): the link's own record of the cause.
No series counts by it yet.
Why an answer that picked was given up is said beside the second half's answer, to a host that asks (`Asked::place_saying`): its deadline passed, or no target of it held.
A decode call's second half says the same two words for a pick it gave up (`Placement::decode_placed_saying`, and the same on a pair's decode side), and none for a call it refuses by name.
One call of the engine takes a request with the answer its host holds, or with none (`InProcess::place_by`): it places by the answer as the second half does, and by the engine itself where there is none.
Every build of the engine in process declares it, so a host writes its placing path once.
The gateway's single placement by an answer is that one call, and so is its pair's.
Each drops the word: no line and no series tell it.
A request that holds no answer is placed by the engine's own call, under the profile it names (`InProcess::place_overriding`).
A request the gateway's own engine decides behind the call tells the controller each side's end, as above.
That is a completion and no dispatch.
It waits for nothing, and a controller records it as above.

## 12. User stages **[partly]**

| Way | On main |
|---|---|
| A stage compiled into the program by its builder | **[built]**: `StageRegistry`, and validation against that table |
| A stage in WebAssembly | **[partly]**: the runtime stands under the feature `wasm`, which is on in the crate's default build; a document names a plugin that its host loaded and handed to the stage table (`StageRegistry::plugin`); no stock program loads one |
| A stage served over gRPC | **[partly]**: the client stands under the feature `controller`; a document names a plugin that its host loaded and handed to the stage table, as for a WebAssembly one; no stock program loads one |

A document reaches both runtimes.
Its `plugins` block names a plugin by the name its host loaded it under, and a profile names it as a filter, a scorer or a picker.
The block states no source.
What code a process runs, and what address it dials, is said by the process's own operator at its start, and by no document: a document can come over the controller's wire.
So an apply, a dry run, a file read again and a replicated or pushed document load nothing and dial nothing.
They bind plugins that stand loaded, and a name the process does not hold is refused at `plugins.<name>`.
Each process checks a document against its own plugins.

Neither stock program takes a list of plugins yet: an option of each, with one start-up file, is **[planned]** (decision 8).

## 13. How it is proven

Rule 6 says classic is the reference.
Rule 7 says the proof is inside the crate.

A gateway may run a document that names a builder's own stages: the builder hands its stage table at the start, and the supplied document is checked against that table (section 12).
Such a document has no classic twin to be compared with: rule 6 speaks of the document that a set of routing flags means.
Its proof is a case of its own (rule 7).

### 13.1 Classic's recorded answers

A *sheet* is a file of recorded lines: for one set of workers and one request, the answer the classic code gave.
A *recorder* is an ignored test beside classic's own code that runs it and writes the sheet.
The sheets are in `crates/grand_central/tests/classic/sheets/`.
A crate test replays each line through the crate and compares.

On main: 24 sheets, 642 lines.

| | Sheets | Lines |
|---|---|---|
| replayed and passing | 23 | 637 |
| recorded, replayed by nothing (`constraint_decider`) | 1 | 5 |
| replayed through the engine (`InProcess`) | **10**, and 31 lines of `prefix_hash` | **227** |
| replayed lines held to an answer of the crate's own, not classic's | | 6 |

A replay of all twenty decision sheets through `InProcess` over worker objects is in work and not on main yet.
On main ten sheets and 31 lines of `prefix_hash` replay through it.
The ten are the three hard-demand sheets (`retry_wire`, `media_refs`, `context_window`; 28 lines), `sticky_rank` (8 lines), `encode_pair` (75 lines), `pair_named` (23 lines), `pair_sticky` (25 lines), `sticky_families` (14 lines), `ruled_turns` (8 lines) and `ruled_pair_turns` (15 lines).

The replay in work was run locally on 2026-11-22, on main (`096c0f5ea`), over the 408 lines that recorded a decision then.
They are 397 of the 560 lines that point 1 below counts today, and the 11 of a rank sheet that has left with its rule.
The engine answers 286 as classic recorded and 28 differently, and 94 cannot be asked yet.

Of the 94, 25 are declined because the request states a hard demand, 16 need a word a request cannot state, 52 are encode requests and 1 is refused at validation.
Runs with one input left off the worker objects (the requests in flight, the load reports, the status, the ring) lose lines, so the replay can fail.

Five things follow, and they are the first work of section 16.

1. **Only the three hard-demand sheets, `sticky_rank`, `encode_pair`, `pair_named`, `pair_sticky`, `sticky_families`, `ruled_turns`, `ruled_pair_turns` and 31 lines of `prefix_hash` (227 lines) go through the engine** in main's own tests.
   The other replays of a decision sheet call the decision function over hand-built candidates.

   Twenty sheets (560 lines) record a decision, and each has to replay through `InProcess` over worker objects.
   The other four (82 lines: `overload` 25, `pair_index` 31, `minimum_tokens` 18, `sticky_rank` 8) record an answer of the host.

   The engine reads the overload verdict that the host's load monitor wrote on the worker object.
   It is handed each prefill's partners with a pair's two lists.
   It names the rank a worker registered, never one of the ranks behind a worker that stands for all of them.
   In a host's own process those answers are classic's own code, which stays, so the 82 lines hold there with no replay.
   For the two rank sheets that rests on a rule of the gateway's change (section 9.2).

   On main `pair_index` replays through the pairing rule a controller derives its pair classes by (`PairClasses::derive`), `sticky_rank` replays over rank objects through `InProcess`, and `overload` (25 lines) replays as recorded through the worker crate's load monitor, built as a host builds it, where the worker is one object for all its ranks.
   Eleven of its lines answer differently where each rank is a worker object, by the one rule stage 4's line names (section 16).
   `minimum_tokens` (18 lines) replays as recorded through the rank cache of that load monitor, where the worker is one object for all its ranks or the object of its one rank.
   No test replays it through the engine's pick among rank objects, which stage 4's line counts (section 16).
2. **23 lines were held to the crate's own answer** (`minimum_tokens` 10, `overload` 6, `sticky_rank` 4, `prefix_hash` 2, `manual` 1).
   The 16 of `minimum_tokens` and `overload` were held by the old engine's store.
   The 6 of `overload` replay as classic recorded now, through the host's load monitor (point 1).
   The 10 of `minimum_tokens` replay as classic recorded now too, through that monitor's rank cache (point 1); three of them are rules of the scorer and the picker, which the engine shares where it picks among rank objects.
   The 4 of `sticky_rank` are held the same through `InProcess`, by the ring and the picker.
   The other three were the engine's.
   The 2 of `prefix_hash` differ from classic there too (a key folds whole blocks).
   One of them turns in the crate on a ring its caller lends (decision 3).
   The other measures which tokens are in a prompt's head, which is then the caller's recipe: it is proven at stage 3, by a gateway test of classic's own function.
   The 1 of `manual` replays as classic recorded now: a sessions rule runs on the two sides of a pair, each side by its own session and under its own cap.
   One answer under a cap differs from classic's, by decision 13 (section 15): the engine moves a prefill side's pin where the pair forms, and classic where it selects the prefill.

   Each of the 23 is made equal to classic or named as an accepted difference: two in stage 1, one at stage 3, the 20 in stage 4.
3. **Five policies have no sheet over a healthy pool**: `round_robin`, `random`, `passthrough`, `least_load` and `consistent_hashing`.
   Their only recorded lines are over pools in trouble.
   New recorders are decision 2.

4. **One limit on "as classic recorded".**
   A pair's refusal names its side in the engine's answer (`Shed::side`).
   The four pair sheets that hold a refusal have theirs compared by reason and by role, where classic names the role.

   They hold 54 recorded refusals on 27 lines, and all 54 agree on both: the pair's decision judges one list for its refusal, as classic's selection does (section 8.2).

   The limit: the 12 ring lines of `all_vetoed` name their workers by the key's order on the engine's own ring.
   They prove the walk past a vetoed worker, not that a key lands on classic's worker (decision 3).
   With a ring its caller lends, the 12 answer as recorded over hand-built candidates (`the_classic_ring_rows_replay_on_a_ring_their_caller_lends`).
   That the lent ring is classic's own is proven at stage 3.
5. **Decision 3 (a) parts the `prefix_hash` sheet in two.**
   31 of its 47 lines say where their requests stand on a ring: 30 list their workers in a request's ring order and one has nothing to hash.
   They replay on a ring their caller lends and hold their recorded answers, the held ten-token line among them.
   That replay calls the decision function over hand-built candidates.
   Through `InProcess::place` over worker objects, with the ring lent and no place stated, the 31 hold their recorded answers too: the engine cuts each request into its heads and the line's ring answers for each (`the_classic_prefix_hash_rows_replay_through_the_one_call_with_no_place_stated`).
   The other 16 measure which tokens are in a prompt's key (15 lines) or how 2,000 prompts spread over eight workers (1 line); the second held line is one of the 15.

   With a lent ring a request's place is the host's to state, so these 16 test the host's recipe.
   In the crate they stay on the crate's own ring with its own hashes, which a caller that lends no ring still runs: 15 hold classic's shares, as on main, and one is held apart.

   A gateway runs that ring for some requests, among them a shadow profile whose live profile reads the ring too, by another word: such a shadow is lent no ring (`Engine::unlent`).
   A single binding's shadow beside a live profile that reads no ring is lent it, and stated its own place.
   So is a pair side's shadow where neither live side reads a ring: two that cut a request by two head rules are each stated the places of their own heads.

   Classic's key recipe and its ring lookup are functions that classic and the lender both call (`PrefixHashPolicy::ring_key` and `HashRing::walk_from` in `model_gateway/src/policies/`), and gateway tests place the policy's own requests through classic and through the engine, worker for worker (`model_gateway/tests/unit/routers/common/placement/tests.rs`) **[built]**.
   A gateway test that puts all 47 lines through both is not written **[planned]**.

Hosted CI's first test line of the crate enables the feature `client`.
It takes `controller`, which takes the feature the engine is behind, so that line runs the engine's own tests.
Decision 11 says how this was closed.

### 13.2 Speed

Classic's cost is counted in the gateway's decision bench: instructions for one decision, for each classic policy at 8, 64 and 512 workers.
That count is the mark the engine has to meet.

The crate's bench of the engine over worker objects is `crates/grand_central/benches/in_process.rs` **[built]**: a cell is one document over a host's worker lists, with the request its callers make.
Every change to a policy shows its cell before and after, with classic's count beside it.

### 13.3 On a cluster

The engine has run beside classic on a cluster twice: 72 engines, 1,024 clients, single requests in conversations of several turns.
"Same worker" is the share of a conversation's next turns that went to the worker of the turn before.
A controller has run on a cluster too, with gateways under it and over mock workers: the last part of this section.

**Through the gateway's option, 2026-11-23.**
One gateway ran with `--grand-central` off and with it on (section 9.3), over the same fleet.
With the option on, the engine ran the document that the routing flags mean.
For `cache_aware` on the earlier head the flags themselves made it.
For the other rows it was supplied as a file: the document the earlier head's gateway prints for those flags, with its profile renamed.
Two builds of the change that brought the engine back were run, both before it merged: an earlier head, and the head that merged as `4da61bd83`.
A run measures 480 seconds behind a warm-up of 120, with no bursts.
No request failed.
A cell is the mean of its side's runs.

| Policy | Build | Runs a side | Who decided | Requests a second | First token p50 / p95 / p99 ms | Same worker |
|---|---|---|---|---|---|---|
| `power_of_two` | earlier head | 3 | classic | 302.15 | 397.02 / 661.99 / 803.00 | 0.0157 |
| `power_of_two` | earlier head | 3 | engine | 302.19 | 397.66 / 662.58 / 802.89 | 0.0157 |
| `least_load` | earlier head | 2 | classic | 301.80 | 363.17 / 573.02 / 678.75 | 0.0160 |
| `least_load` | earlier head | 2 | engine | 302.46 | 364.60 / 577.24 / 688.19 | 0.0163 |
| `cache_aware` | earlier head | 2 | classic | 420.03 | 207.15 / 420.97 / 522.69 | 0.9963 |
| `cache_aware` | earlier head | 2 | engine | 419.55 | 207.93 / 424.22 / 528.68 | 0.9964 |
| `cache_aware` | merged head | 2 | classic | 420.28 | 207.18 / 423.07 / 525.23 | 0.9965 |
| `cache_aware` | merged head | 2 | engine | 419.43 | 208.10 / 422.53 / 527.16 | 0.9965 |

A difference is told apart here when it is larger than each side's spread: the largest of a side's runs less its smallest.
The spreads stand in parentheses, classic's first.
With two runs a side, told apart means seen twice, not proven.

- `power_of_two`: not told apart on any measure of the table.

- `cache_aware` on the merged head: not told apart on any measure.
  The engine served 0.85 requests a second fewer, inside classic's own spread (1.44 and 0.42).

- `cache_aware` on the earlier head: the engine served 0.48 requests a second fewer (0.11 %; 0.38 and 0.10), and its p99 was 6.0 ms later (1.15 %; 2.67 and 5.26).
  Its p50 and p95 are not told apart.

- `least_load`: the first token is later with the engine, by 1.4 ms at p50 (0.39 %; 0.84 and 0.24), 4.2 ms at p95 (0.74 %; 1.44 and 0.58) and 9.4 ms at p99 (1.39 %; 5.47 and 1.13).
  The requests a second are not told apart.

One measured run of the earlier head is left out of the table.
Under a supplied `cache_aware` document that head applied no cache event: 397.97 requests a second, same worker 0.8942.
The merged head applies them, as its rows show.

Those runs held no pair, no encode request, no bursts, no other policy and no controller.

**Through the earlier integration, 2026-11-22.**
One run for each line, through the gateway integration that stage 0 took out.
It showed the faults of the engine's own record of sent prefixes (section 4.5), under a document whose prefix stage reads that record alone.
The two-tree lines ran on a build 32 commits later than the others, so their speed is not proven to be the record's alone.

| Load | Who decided | First token p50 / p95 ms | Same worker |
|---|---|---|---|
| steady | classic, by cache events | 207.95 / 423.78 | 0.9960 |
| steady | engine, by its own record | 240.55 / 532.34 | 0.8944 |
| steady | engine, record as two trees (a closed draft) | 206.41 / 420.10 | 0.9979 |
| bursts | classic, by cache events | 480.34 / 848.99 | 0.9982 |
| bursts | engine, by its own record | 834.53 / 1497.56 | 0.5150 |
| bursts | engine, record as two trees (a closed draft) | 482.12 / 853.12 | 0.9988 |
| steady, the record beside cache events (a 90-second look) | engine, by its own record | 359.44 / 578.56 | 0.0647 |
| steady, the record beside cache events | engine, record as two trees (a closed draft) | 208.81 / 424.85 | 0.9970 |

In the steady run with the old record, 12,050 of 12,936 next turns moved where the earlier prompt was 14,000 tokens or more, and 1,881 of 139,710 where the later prompt was under 13,000.
Classic ran with cache events in every line; its own token tree was not run on the cluster.

The two-tree record costs memory: the gateway held 380 to 839 MiB in the steady run with it, against 282 to 476 MiB with the old record, and 283 to 707 MiB against 250 to 425 MiB under bursts.
It is bounded by the tree's size bound and the time between two eviction passes.

**Under a controller.**
One controller ran with one gateway under it, and with three where a line says so, over mock workers: no time below is a model's.
Two builds of main ran: `39b1c1f16` for the limit of 240 requests a minute, `46bd3ac71` for the rest.
Each result is one run, counted over a measured window after a warm-up.

One tenant flooded a limit of 240 requests a minute by tenant, while three other tenants each asked 119 to 136 a minute.

- One gateway, `enforce`: the flooding tenant got 240 answers in each of four whole minutes.
  Each of its 1,511 refusals in those minutes was a 429 under `policy_rate_limit_exceeded` with a `Retry-After` of 1 second, and no other tenant was refused.
  Between the controller's first and last read of those minutes, 239 seconds apart, its counters moved by 2,384 passed and 1,501 refused.
  The clients' rows of the same seconds count the same.
- One gateway, `count-only`: nobody was refused, the flooding tenant got 1,298.2 answers a minute, and the controller counted 4,214 requests under `would-refuse`.
- Three gateways, `enforce`: the tenant got 240 answers across the three in each of three whole minutes: one limit for all three, not one each.
  With a `share` of 0.333 written it got 240, 241 and 240: the controller's count reads no `share`.
- Three gateways, `enforce`, the `share` of 0.333, and the controller's pod deleted under the load: every answer of the run was a 200 or the limit's 429.
  Each gateway decided by its own engine for 18 to 19 seconds, and its own counter passed 143 to 148 requests and refused 13 to 15.
  The tenant got 653 answers in the whole minute of the change, against 240 in the minute before it and 239 and 241 in the two after it.
  Three counters passed its requests in that minute: the old controller's, then the gateways' own, then the new controller's, and a counter starts full.
- A limit of 60 requests a minute, one client: 60 answers in each of two whole minutes.
  Each of its 118 refusals carried a `Retry-After` of 1 second, and each of the 118 requests it sent after that wait was answered.
- A limit of 120,000 tokens a minute, eight clients that each asked 2,000 prompt tokens a request: 45 and 47 answers in two whole minutes, and 952 refusals.
  That is fewer than the 60 a minute that 2,000 tokens a request would give: the run kept no token count, so what a request was charged was not read.

A hold ran over six mock workers that each ran eight requests at a time; the controller read their load every ten seconds.
One admission held the bands below 0 at a capacity of 8 a worker, over the workers' running and queued requests and the controller's own sends.
Its longest wait (`queue_timeout_ms`) was 60 seconds, its `queue_size` 500 requests, and its `Retry-After` 10 to 30 seconds.
A bulk tenant in band -100 sent from 48 clients with no pause between requests.
An interactive tenant in band 0 sent from 16 clients, 15 with three gateways, that paused one to three seconds.

| The hold | Bulk answers a minute | Bulk refusals | Interactive first token p50 / p95 ms |
|---|---|---|---|
| `count-only` | 1,087.0 | 0 | 432.04 / 2,323.77 |
| `enforce` | 286.7 | 0 | 26.83 / 948.34 |
| `enforce`, three gateways | 285.0 | 0 | 27.22 / 886.39 |
| `enforce`, the controller's pod deleted under the load | 258.8 | 4 | 26.87 / 623.53 |

- Under `count-only` the controller refused nobody and counted 2,156 requests under `would-hold`, every one in band -100.
- Under `enforce` the controller held every bulk request of the window on a ticket: 860 held, none passed at once, and nobody refused.
  Each of the 813 tickets that ended in the window ended by its turn.
  A ticket waited 8.09 seconds on average, the waits' sum over the tickets' count, and the bulk tenant's first token came at 8,164.09 ms p50.
- Three gateways shared one hold: each gateway's bulk requests were answered 94 to 96 times in every whole minute.
- A longest wait of 2 seconds, the bulk tenant alone: a wait that ran out was refused at the longest wait and not before.
  The run's 223 refusals were each a 429 under `policy_hold_timeout` after 2,003 to 2,028 ms, with a `Retry-After` of 10 to 30 seconds.
- A `queue_size` of 4, the bulk tenant alone: a full hold refused at once.
  The run's 216 refusals were each a 429 under `policy_hold_full` with a `Retry-After` of 10 to 30 seconds.
  A refusal of the measured window took 2.2 ms at p50, and the controller never held more than 4 tickets.
- The controller's pod deleted under the load: the gateway decided by its own engine from 2.2 to 15.2 seconds after the delete, and under the controller again at 16.2 seconds.
  It placed no bulk request by itself in that gap: its own metrics count 48 requests held on tickets of its own.
  In each of the 14 seconds in which its own engine decided, the requests that began were the interactive tenant's alone.
  All 126 interactive requests of the gap were answered.
  Of the 48 bulk requests in flight or waiting at the delete, 44 were answered and 4 got the 429 under `policy_hold_timeout` at the longest wait of 60 seconds.
  Each of the 4 was answered at its next try.

In each run above but the two that deleted the controller's pod, the controller decided every selection of the measured window.

With no admission, a load tool sent requests for a prefill-decode pair to three gateways under the one controller, at a fixed rate.
At 63,999 requests a second across the three, no request failed.
The three gateways' `smg_router_request_duration_seconds` read 0.65 to 0.76 ms at p50 and 1.09 to 1.26 ms at p99.
That series times a request in a gateway's pair router, from before its placement to its answer, with the ask of the controller and both mock workers' answers in it.
The controller used 1.11 cores.
The gateways' own engines decided 646 of the window's 4,060,620 selections; in a run of the same step before it, 4,480 of 4,223,976.
The controller's `smg_grand_central_decide_busy_total` and `smg_grand_central_decide_budget_outlasted_total` stayed at 0 through both runs, and a gateway keeps no count of why it decided by itself.
The runs give no cause for those selections.

A limit by tenant of 1,000,000 requests a minute, over 1,024 tenants, was compared with no limit.
Each side ran two steps at 31,998 requests a second, and no request failed.
Each cell below holds the two steps.
The CPU and the bytes are a request's, with the controller's idle use taken off; the bytes are what its network interfaces received and sent.

| The controller | CPU a request, ms | Resident memory, MiB | Bytes received a request | Bytes sent a request |
|---|---|---|---|---|
| With no limit | 0.0199, 0.0197 | 49.6, 49.9 | 316.6, 320.93 | 226.33, 226.3 |
| With the limit | 0.0203, 0.0201 | 50.5, 50.2 | 329.77, 333.65 | 228.59, 229.26 |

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
  a match by the estimate (`match.uncached_tokens`) is built on a `single` and on a `pd-pair` binding, in a host that asks by the placing calls, off the model's index of cache events alone, a pair's over its prefill list, whose decode decided again states the count of the pair's first call, beside an admission that holds requests too, whose ticket keeps the depth a request's estimate read to its turn, and beside `override: allowed`, where the lookup of the binding that takes a named request takes its one estimate, and is refused under `epd` and through a served controller, whose frames carry no estimate;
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

Each is the maintainer's.
Work inside the crate goes on where a decision is not needed for it.

All nineteen at a glance.
An answer can be as short as the numbers with their letters.

| # | Decision | Recommended | Needed for |
|---|---|---|---|
| 1 | The name of a cache partition | (a) the host hands the entry already named | the host's two trees, read for `cache_aware` (both trees' entries are built) |
| 2 | Recorders for the sheets that are missing | (a) new recorders beside classic's code, for the ring, the sticky override and `least_load`; (b) a crate test that names classic's rule, for `round_robin`, `random` and `passthrough` | proof against classic for those policies |
| 3 | The hash ring | (a) the host lends its ring now; (b) one shared ring with the controller's switch | `consistent_hashing` and `prefix_hash` |
| 4 | Where a placement stays during a request | (a) inside the load guard | the gateway's integration (stage 3) |
| 5 | How the controller comes onto the one engine | (a) whole, in one switch | stage 4 |
| 6 | No answer in time under a controller | (b) the gateway decides by itself with the same engine | stage 5 |
| 7 | Shadow and explain | (a) built on the kept engine before the old one is deleted | stage 4 |
| 8 | User stages in WebAssembly and over gRPC | (a) left as library code | nothing now |
| 9 | The gateway's options | three with stage 3, the address and TLS options with stage 5 | stages 3 and 5 |
| 10 | What the controller needs in the worker crate | one list type, and a load monitor that can be stopped; the other worker facts are kept beside the object; recommended: one set of overload thresholds for each worker | stage 4 |
| 11 | The crate in CI and in the published set | closed inside the crate: the feature `controller` takes the engine's feature; (a) out of the published set until stage 3, and as it went (b): the crate stayed in it | CI's run of the kept engine's tests; stage 0 |
| 12 | The last report of a worker whose load call fails | (a) the engine alone reads it, about 40 seconds at most at the default poll | rule 6, for the documents whose stages read load reports |
| 13 | Where a capped sessions rule moves a pair's prefill pin | (a) where the pair forms | rule 6, for a pair under a sessions rule that states a cap, and for an encode request under a sessions rule |
| 14 | Round robin's order across deciding threads | recorded, the answer is open: (b) every pick takes one step of the counter | rule 6, for `round_robin` where several threads decide |
| 15 | The workers a session's first request reads | recorded, the answer is open: (a) the workers its turn asks about | rule 6, for a sessions rule that leaves a new key to round robin |
| 16 | `least_load`'s count of a request that is never sent | decided 2026-11-24: (a) the engine counts a send at its dispatch; turned for a pair's decode alone: (b) it is counted where its side is issued | rule 6, for `least_load` where a route refuses a request behind its selection |
| 17 | The pick among workers that tie at the fewest requests | decided 2026-11-25: (a) the engine draws among them | rule 6, for `prefix_hash` where it places a request by load |
| 18 | The workers a tree decision reads over a large list | decided 2026-11-26: (a) the engine reads a draw of 16 and the workers its host names | rule 6, for `cache_aware` in a tree over more than 32 workers, with its `kv-pressure` gate off |
| 19 | A worker whose card states a context window of 0 | decided 2026-12-03: (a) a window of 0 states none, and such a card gives its worker's row no window | rule 6, for a found worker whose card states 0 itself |

### Decision 1: the name of a cache partition

*Needed for:* the host's two trees, which the engine reads for `cache_aware` (section 4.5).
A request's entry in a tree must be named as classic names it.

| Option | Cost |
|---|---|
| (a) The host hands the entry already named, with the length of the partition's marker at its start. The engine takes it as it takes the prompt's hash seeds today. | About 70 lines in the crate, and about 15 lines (an estimate) in the gateway's one integration, calling classic's own two naming functions, one for each tree. The naming is then the host's to keep: a host that hands a plain entry for a partitioned request lets two tenants' prompts match. |
| (b) Classic's naming (336 lines) and its two functions move into the kv-index crate. | A move across 12 files, 10 of them in the gateway. No behaviour changes. |

Under (a) the engine also states for itself which of the three records a request reads (the rule of section 4.5), about 12 lines.
Classic has that rule inline, so there is no function to call.
Classic's `cache_aware` sheet has lines for all three records (12, 13 and 3) and holds the engine's rule equal to classic's.
The other way is one function in the kv-index crate that classic calls too: about 90 lines, and it touches the gateway.

**Recommendation: (a).**
Nothing is copied and nothing moves.
Work on it is on main, in the crate and in the gateway: the gateway hands a tokenized request's entry already named, by classic's own naming function, and lends its token tree.

### Decision 2: recorders for the sheets that are missing

*Needed for:* proof against classic for `round_robin`, `least_load`, the hash ring, and the sticky override under five more policies.

| Option | Cost |
|---|---|
| (a) New recorders are allowed as ignored tests beside classic's code. | Files under `model_gateway/`, tests only; nothing the gateway runs changes. One small change for each recorder. |
| (b) No new recorder: a crate test states classic's rule and names classic's line. | Nothing outside the crate. Weak for a hash, a table of sessions or a sum of loads. |

**Recommendation: (a)** for the ring, the sticky override and `least_load`; (b) for `round_robin`, `random` and `passthrough`.

### Decision 3: the hash ring

*The fact:* the crate's ring and classic's ring use different hashes.
In a local comparison 879 of 1,000 routing keys landed on another worker at 8 workers, 1,973 of 2,000 at 64 and 1,996 of 2,000 at 512.
A session would move when a gateway changes to the engine, and two gateways in different modes would disagree.

| Option | Cost |
|---|---|
| (a) The host lends the ring it keeps; the engine asks it which workers a routing key reaches. | Crate only: one deletion and four changes. The option in full follows the table. |
| (b) Classic's ring (one file, 508 lines) moves to a crate both sides use. | A pure move, about 15 lines changed beside it. The gateway, the engine and the controller then build one ring type. |
| (c) The crate's ring is changed to classic's hashes. | About 125 lines. Classic's recipe written twice; a gateway would keep two rings for a model. |

Option (a) in full:

- **The work.**
  The crate's ring beside a worker list is deleted (1,728 lines removed, 230 added, 17 files).
  The four changes are about 580, 270, 450 and 550 changed lines, about 370 of them product code and 1,050 proof.

- **What it gives.**
  The host lends its ring through one trait (`LentRing`) and states where a request stands on it.
  For such a request the crate then reads no ring of its own, so the request is placed on classic's own ring.

- **The price in proof.**
  16 of the 47 recorded `prefix_hash` lines measure which tokens are in a key (15 lines) or how prompts spread over workers (1 line).
  In the crate they keep replaying on the crate's own ring.
  One of the 15 is held apart (section 13.1).
  The other 14 and the spread line hold classic's shares, as on main.
  For a gateway they are proven at stage 3 (section 13.1).

- **Classic's own code.**
  On main classic's key recipe and its ring lookup are functions that classic and the lender both call.

- **A controller.**
  A controller has no classic ring to be lent.
  For a routing key it lays that ring itself, by the recipe the wire contract spells, and walks it from the place a gateway's frame states (section 8.1, "One ring under a controller").
  So a routing key keeps its worker under a controller, and no code of classic's ring moved for it.
  Under `prefix_hash` the frame states where the prompt's heads stand, and a prompt keeps its worker under a controller too.
  A frame that states no place is still placed by the controller's own ring.
  So is a prompt named to `prefix_hash` under a binding whose own profile places a routing key by its text.

- **The word.**
  A host that lends its ring to every request a ring places says so in its stage catalog (`StageRegistry::lending_rings`).
  Its check and its settings then hold a prefix ring to no block size where the lent ring places the ring's profile (section 3.3).
  A gateway says the word.
  A controller does not.

**Recommendation: (a) now, (b) with the controller's switch.**
Not (c).
Work on (a) is on main in the crate and in the gateway: the gateway lends the ring it keeps, for a key's own text and for a request's heads.
A controller places a routing key on that ring by the wire contract's recipe, with classic's ring where it stood.

### Decision 4: where a placement stays during a request

*Needed for:* the gateway's integration (section 9).

| Option | Cost |
|---|---|
| (a) Inside the load guard: the worker crate's `WorkerLoadGuard` gets one optional field. | One small addition to the worker crate. No route keeps the placement itself: every route already keeps the guard for as long as the request is on its worker. A route that tells an outcome keeps a handle on the request's end as well, in its answer or with its stream's reader (section 9.2). |
| (b) Each route keeps the placement beside its guard. | No change to the worker crate. Every route changes, which is what made the earlier integration wide. |

**Recommendation: (a).**
Taken with the integration, not before.

### Decision 5: how the controller comes onto the one engine

| Option | Cost |
|---|---|
| (a) Whole: the kept engine is finished and proven in the crate, the controller's parts are added beside the old engine, one small change switches the deciding threads, one deletion follows. | Nothing of the new path runs in a controller until the switch. The types both engines share move out of the old engine's file first (section 5.7). |
| (b) Document by document, behind a test at apply. | A test at apply, two load pollers for a time, a temporary call, and refactors inside the old engine that are deleted afterwards. |

**Recommendation: (a).**

**As taken.**
The deciding threads were switched for a single request first (section 10.1), and the store-backed engine's type was deleted behind that step.
A pair at its prefill, its decode call and an encode request that carries its items are decided by the one engine over worker lists too.

### Decision 6: a gateway under a controller that gets no answer in time

| Option | Cost |
|---|---|
| (a) Refuse the request (503). | The simplest. Every blink of the controller is an outage of the gateways. |
| (b) The gateway decides by itself with the same engine, under the document the controller pushed, over the worker list it follows. | The gateway has the engine from section 9. Its costs follow the table. |
| (c) A fixed simple policy, such as round robin. | Small. The fallback behaves unlike the policy in force. |

The costs of (b):

- The document comes by the controller's push.
  The controller sends it on the session, and the gateway puts each push it takes in force on its own engine.
  A pushed block size moves the page of the trees the gateway lends that engine.
  A push with a shadow outside the `single` phase is refused as a start refuses it (section 11).

- Gateways and controller must be built with the same stages.

- The gateway decides without load reports and cache events, over a worker list that no longer changes: a worker that dies meanwhile is seen by the gateway's circuit breaker only.

- The controller's in-flight counts miss a request that a gateway placed by itself: its dispatch message names no worker.

**Recommendation: (b).**
The contract was written for it: it has a push of the document "for every fallback engine".

### Decision 7: shadow and explain

The engine runs a single request's shadow, and counts as skipped one that reads affinity rows of its own.
Inside a lent placement map a head stands by the live profile's test of a worker.
So a shadow that reads the live rows is counted as skipped too where the engine cannot tell that both profiles hold a worker to one test.
The rule is of a request that reaches a boundary of the map.
The engine can tell for two profiles that list the same built-in filters, and for two it asks no holder's test of, where each is a plain ring that may hold a key across the overload veto or neither is.
It cannot for a profile whose filters it asks by a call each, as under a room rule of an operator's own.
It runs a pair's shadows by side at the pair's first decision and at an encode request's, and the decode side's at a decode decided again, where a host decides in its own process.
It counts them by side, a decode decided again apart.
Where a fact of the request chooses among a model's `pd-pair` or `epd` bindings, each of a pair's decisions asks the shadows of its request's own binding, and counts under it.
An encode request's sides are asked behind its decision, over the workers its pair's decision read.
Where an item then finds no encoder, the request is turned away and each side is counted as skipped.
A side its binding's sessions rule or its picker's assignment places is shadowed under the same rule or assignment.
Under the rule its shadow starts from the session pins the live side read, and writes none.
A shadow with a picker of its own runs its own profile beside a side the assignment alone placed.
A shadow that reads a ring where neither live side does is stated its own place on the lent ring ahead of that run, as a single request's shadow is.
A host reads the shadow counts in one call of the engine (`InProcess::shadow_counts`).
A gateway shows them at each scrape of its metrics endpoint, as the series `smg_policy_shadow_decisions_total`.
A served controller shows its own under that name at each scrape of its endpoint.
A gateway takes a document that names a pair's shadows.
A served controller asks each side's shadow at a pair's first decision, and counts it behind the filing of the pair's leases.
At an encode request's first decision it asks each side's shadow right behind the engine's pass, and counts it behind that same filing.
At a decode call it asks the decode side's shadow beside the decode decided again, and counts it behind the issue of that side.
It counts a pair's words and a call's beside a shed too, and counts none of a decision whose filing the store refuses.
A pair is answered ahead of the pair's decision there where a list holds no worker, or none that its gateway dials.
So is a pair whose wire modes or subset hint leave it none of those workers.
Such a pair counts no side.
A decode call is answered ahead of its decision in the same cases, by its decodes' list alone, and counts none.
An encode request is answered so where a pair is, and one whose items carry keys where its gateway dials none of its encoders or its wire modes or subset hint leave it none.
A pass of the engine that ends ahead of its pair asks no side either.
A request declined for the profile it names is answered ahead of the engine too, and counts no side.
A pair, an encode request or a decode call whose workers its gateway vetoes is decided by its profiles.
Where they shed it, its shadows are counted as skipped.
The explain sample is kept by the served controller, and by the engine in a gateway's process for a single request and a pair's first decision.
There an encode request decided with its items, a decode decided again and a pair's shadows are in no record.
The gateway answers a kept record at `GET /policy/explain/{request_id}`, in the JSON the crate writes one in.
A request whose route states no id of its own is found by the gateway's own id of it, the one its response's `x-request-id` header shows (section 9.2).
Under a policy spec that keeps a sample or issues session ids the gateway states its own request id under `x-smg-request-id`, and a client's value there is replaced.
Under a spec that does neither the gateway neither writes nor reads that header, and a client's value stays as it came.
A configuration that names that header for a use of its own is served as for any header it names so.
Named as a request id header, it is read and rewritten by the request-id layer where it is the first configured header that is present.
No worker is sent the header in either case.

A binding of one profile can name a canary: a second profile that decides a share of the binding's requests, where a shadow's answer is only counted.
The engine over worker lists draws a request at its whole decision: one value of a stream of the canary's own, in a hundred, under the share.
The stream is opened under the session key's fingerprint where the request carries a key, and under the request's seed where it carries none.
So a key stays on one side while the share stands, on every host, and a raised share only moves keys to the canary.
A request the draw takes is decided whole under the canary's profile, in the place of the binding's own: the binding's sessions rule, its pins and its word for a pool the overload veto empties stand for both.
That decision is a live one.
Its lease is the one issued, its trace names the canary profile, and its words are told as every lease's are (section 6).
No request of such a binding is answered by one pick, and none the canary takes by the rows its key names.
The canary profile decides over what the binding's own profile is handed, so the validator takes it only where that is what it would be handed live: the same affinity rows or no column.
A hash ring is the one thing it may read by a place of its own, on a binding of one profile: by another form than the binding's own profile, by another depth of the prefix form, or behind an own profile that reads no ring.
Where no ring is lent, each ring stage places by its own ring, the canary's too.
Under a lender, a request is made with its places stated by the binding's own profile's word.
A host that asks by the placing calls asks the canary once, of the made request, and states a request the canary takes the canary profile's places in the place of the binding's own (`Canary::ring_of_its_own`): one list a request, the deciding profile's.
A document that names such a canary hashes every request's blocks at its making, as one that names a shadow does: a request the lent ring places may be keyed by its blocks on the second profile's own ring.
A lender whose requests a maker of its own makes states one list for both profiles, so the validator refuses such a canary through it by the canary's path, as it does on a pair's side and in a document that matches by a fact of the request.
A controller's frames state one list too, and it lends its ring to the frames that state a place.
So the validator refuses such a canary through a controller's catalog, until a frame can state the canary profile's places.
A canary profile that shows its rows to a plugin is named no rows.
Where no stage of it reads the affinity column it is taken, and decides less the rows named for the binding's own profile.
Where one does, it is handed the column whole: it is refused behind a profile that is named rows, and where it reads the record of sent prefixes by another source than the binding's own profile's.
The needs of its stages join the needs of the binding's place.
A request that names another profile (`override: allowed`) is decided under the document held for that name, which writes no canary on its binding: the canary draws none of those.
A binding may name a shadow beside its canary.
The shadow is asked beside the requests the canary does not decide, and a request the canary decides asks none and counts none: a shadow's kinds are an answer against one live profile.
A canary of every request beside a shadow is refused.
A canary may name its requests in the place of a share: the tenants whose requests it decides, under a catalog that says its host states each request's tenant, or a header a request carries, read as a binding's `match.header` reads it.
Nothing is drawn then.
A session whose requests differ in the header falls on both sides, and a pinned key keeps its worker whichever profile decides.
A document that writes any other `canary` is refused: no engine runs it.
An `admission` switched on runs under `mode: count-only` in an SMG gateway, in the standalone service and in a host that links the library.
Under `enforce` it runs in a host that says it holds requests: such a host that links the library, and an SMG gateway whose priority scheduler is off.
The standalone service takes that mode: an ask that says its host holds requests takes a ticket there, and any other ask is shed where it would be held.
On an `epd` binding it takes that mode too: a frame with an item takes a ticket there.

A `pd-pair` binding names its canary's profiles by side (`canary.profiles`), as it names its own, and a side left out keeps the binding's profile.
An `epd` binding names its canary the same way, for the two sides of its pair and for its encode side.
An encode request's pair is decided by the pair's own decision.
Each item's encoder is decided by the profile the canary names for the encode side, for a request the canary takes, and by the binding's own encode profile for every other and under a canary that names none.
The encode pass reads the encode profile ahead of the pair, so it asks such a canary at its start, by the facts the pair's first decision asks by: a request's items and its pair fall on one side.
That profile is held to the binding's own encode profile, as a side's is to its side's, and no picker of it places by the sessions rule.
Where it holds a scorer, a document that stood whole stands whole no more: an encode request's rows are read from the worker objects, and a pair's rows rest as before.
An item's encoder decided by itself reads no canary.
The canary takes a pair whole.
The pair's first decision asks it, by the session key or by the request's seed, and both sides run under the canary's profiles.
A decode decided again follows its pair.
The pair says whether its canary decided it, and a caller that holds the pair's first target asks the canary nothing again, whatever its own call states.
The spec in force names the profile then: the canary's decode profile where it names a canary, the binding's own where it names none.
The engine's own two entries hold no pair and ask the canary again: by the call's own request, or by the first decision's seed where the caller hands it.
With neither, the binding's own decode profile decides a pair with no key under a share: a second draw would put a pair on both sides.
Each side's canary profile is taken where it reads what the binding's profile of that side is handed.
It may hold a plugin stage.
The plugin is asked for the pairs the canary takes, over that side's workers.
A decode decided again asks the decode side's plugin alone.
An encode request's first decision writes no veto into a row.
So a pair the canary takes is declined there beside a veto on the list of a side whose canary profile holds a plugin stage.
A host is told that a decode decision shows its rows where the canary's decode profile does.
Each side's canary profile joins the binding's word of its rows, and a binding that names a canary is asked by no draw of its sides.
A pair the canary takes asks no side's shadow.
Such a pair says so by one bit of its decode byte (`DecodePlacing::under_canary`).
Its first decision writes what the canary answered, and a decode decided again what decided that decode.
Its placement labels each side by the profile that ran it.

A host takes a pair's canary by a word of its catalog: that it hands a later decode its pair's first decision (`StageRegistry::following_first_decisions`).
The validator refuses a pair's canary by its path over a catalog that does not say so, and the stock table does not.
The placing calls keep the word by themselves, so their sum says it (`StageRegistry::asking_by_placing_calls`).
An SMG gateway says that sum, and so takes a pair's canary.
A served controller decides a later decode off a file of leases, which keeps beside a pair's decode side whether the canary took the pair: the decode call follows that word.
So it says the word of itself, over every catalog it is bound over.
A host that takes a pair's canary takes an `epd` canary's encode profile with it.

| Option | Cost |
|---|---|
| (a) Build shadow and explain on the kept engine before the old engine is deleted. | Work inside the crate, after the policies are proven. Both features survive the switch. |
| (b) Delete them with the old engine and refuse them in a document until rebuilt. | The switch is sooner. Two documented features are gone for a time. |

**Recommendation: (a).**
They are how an operator tries a policy safely.
They wait behind the proof of the ten policies.

### Decision 8: user stages in WebAssembly and over gRPC

Two runtimes that no document reached: 16,039 lines when this was written.
Since the `plugins` block a document reaches both, through a plugin its host loaded (section 12).

| Option | Cost |
|---|---|
| (a) Leave them as library code until the engine and both hosts are done. | Nothing new. The WebAssembly runtime stays in the crate's default build, and both runtimes' tests stay in its gate. |
| (b) Add the `plugins` block and a loader now. | New work beside the essential work. |
| (c) Remove them until they are needed. | A large deletion; a rebuild later. |

**Recommendation: (a).**

### Decision 9: the gateway's options

A new option needs the maintainer's yes.
The integration of section 9 brings three: `--grand-central on|off`, `--policy-spec FILE`, `--print-policy-spec`.
A gateway under a controller (section 11) brings `--grand-central-address` and three TLS options.

**Recommendation:** the first three with section 9's change, the others with section 11's.
As it went: the address came first and alone, with a plain dial.
The root came next (`--grand-central-ca-cert-path`), and the dial is TLS under it.
A client certificate and its key are not built.

### Decision 10: what the controller needs in the worker crate

*Needed for:* section 10.2.
Not needed before the controller's switch.

| Need | Option recommended | Cost |
|---|---|---|
| A model's lists by role and protocol, with the engine's value beside each | one type in the worker crate that the gateway and the controller both use | 279 lines added; the gateway moves onto it at its integration |
| A load monitor that a controller can stop when it stops leading, and start again | one public `stop()` on the worker crate's monitor | about 110 lines with its test |
| The facts of a worker's record that a worker object does not hold as the record states them, among them zone, the encode offer, vision, the admission window, the demand facts and pairing | the controller keeps them beside the object (10.3, built); a fact moves to a field of the worker crate's object when that crate has one that holds it as stated, checked against the crate first | 245 lines of code for what is kept beside the object |

One more point under this decision.
A document can write an `overload` block for each binding, and a worker may state thresholds of its own.
A worker object holds one set.
**Recommendation:** one set for each worker, the worker's own values over one default of the program, as the classic policies have it.
An external worker takes its own values alone, over no default.
Classic registers it with no threshold at all.
What that leaves of a binding's block:

- **Its two numbers [built].**
  A block names none.
  A document that names one is refused when it is applied, by the number's path, and the refusal says where a number is stated: a worker's registration, or its program's default.
  The two that a gateway's routing settings state are the defaults its worker objects are built with where the switch below is on, and the crate's translation of those settings writes neither onto a binding.
  A gateway states them on its command line, beside a supplied document too.
  A standalone controller states them on its own command line, by the gateway's two flags, and its worker objects are built with them: the flags' defaults are 8 queued requests and 0.8 usage.

- **Its shed word [built].**
  A binding keeps whether a request is shed when every worker is vetoed.
  A decision reads it.

- **Its switch [built].**
  Whether the program's default vetoes at all is one word for the bindings a host runs, because the default is the program's: one for every worker object that takes one.
  The host reads it where it builds that default.
  A gateway that runs a supplied document reads it at its start, and refuses a document whose bindings disagree on it, or on the shed word: its routes read one shed word for the process.
  It also refuses one whose block is on where the gateway states neither number.
  With the switch off the gateway builds its worker objects with no default.
  A binding with no block says the defaults.
  A standalone controller reads it at each document that takes force: its document door states the word on the holder of its worker objects behind each generation's entry, under the door's lock, and the objects the word changes are built again before the entry returns.
  Its default is off where every binding switches it off.
  A controller refuses a document whose bindings disagree on it, by the path of the first binding that differs from the first, at every pass of its document door: a start, an apply, a dry run, a rollback, a spec store's bind and a leader's generation that a standby follows.
  At a standby's restore the snapshot's rows are built ahead of its generation: where that generation moves the word, a row it changes is built twice.
  A worker's own thresholds veto either way.

### Decision 11: the crate in CI and in the published set

**How does CI run the kept engine's own tests?**

*The fact:* the kept engine compiles only under the feature `in-process`.
The feature `controller` takes it.
The first of CI's four test lines of the crate in `scripts/ci_rust_tests.sh` enables `client`, which takes `controller`, so that line runs the cases behind `in-process` and the test target `caller`.

| Option | Cost |
|---|---|
| (a) The crate's default build includes the feature: one line in the crate's manifest. | Measured: two of CI's four lines then run the 82 cases, in under a second more. But a default build of the crate goes from 147 to 272 packages, the controller's image and three bench workflows then build the engine in, and two READMEs become wrong, one of them outside the crate. |
| (b) CI's first test line names the feature: one line in the script, outside the crate. | That line builds the same 364 packages with it and without it, and nothing else builds differently. |
| (c) The crate's test-only dependency on itself names the feature: inside the crate, and no product build changes. | But every build that takes the crate's test-only dependencies then builds the engine too: CI's two lines that test one feature alone, the lint of `operator` alone, and the three bench workflows that (a) names. Not measured. |

**As taken.**
Closed a fourth way, inside the crate: `controller` takes `in-process` and `worker-host`, the two features the controller's switch (section 10.2) builds on.
A build with `controller` or `client` then compiles the kept engine and the worker objects, and a controller built with `controller` alone keeps worker objects as the stock binary does.
No line outside the crate changed.

**Is the crate published before it is ready?**

*The fact:* the earlier integration added the crate to the published set: four lines in two release workflows and the release version check.

- (a) Stage 0's change takes the four lines out, and they return with the gateway's integration (stage 3).

- (b) They stay.

**Recommendation: (a).**
As it went: (b).
No change took the lines out, and the gateway's integration is on main.

### Decision 12: the last report of a worker whose load call fails

*Needed for:* rule 6 (section 1), for the documents whose stages read load reports.

A worker's load call can fail while the worker goes on serving.
The worker crate's load monitor drops the worker's report at that poll.
Classic then scores the worker as one with no report: `least_load` starts it from the score of its best reporting peer.
So a worker that had stated a full queue can be drawn again at the first failed call.

The monitor keeps such a report beside its entries where the report states a running or waiting request.
The kept report ends when the worker's load call answers again, when a load record of the worker arrives on its event stream, and when the worker leaves or is no longer ready.
It ends no later than the first poll that finds its sample 30 seconds old: at the default poll of 10 seconds, about 40 seconds after the sample.
One read gives it, `LoadSnapshot::report_or_kept`, and the engine's rows and signal cells take that read.
Classic's reads, `LoadSnapshot::report` and `LoadSnapshot::get`, give no kept report.

So while a report is kept, the engine and classic can answer differently under the same routing flags.
The engine charges the worker its last report and every request sent to it since that report's sample.
Classic scores it as a worker with no report.

| Option | Cost |
|---|---|
| (a) The engine alone reads the kept report. | Classic's answers do not move. With the option on, a worker whose load call fails while it serves is charged its last report for up to about 40 seconds at the default poll, and can be under-used that long. In that window the engine differs from classic, by this decision. |
| (b) Classic's reads take the kept report too. | The two agree. Classic's answers change for every policy that reads a report, and each of those reads pays a second look-up where a worker has no entry. |
| (c) No stage reads it. | The two agree, and classic's answers do not move. A worker that stated a full queue is scored from its peers at the first failed load call, and can be drawn again. |

**Recommendation: (a).**
A failed call is not a worker that never reported.
The kept report is bounded by its own sample, and classic stays as recorded.

**As taken.** (a) is on main: the monitor keeps the report, the engine's rows and signal cells take it, and classic's reads are as they were.

### Decision 13: where a capped sessions rule moves a pair's prefill pin

*Needed for:* rule 6 (section 1), for a pair under a sessions rule that states a cap, and for an encode request under a sessions rule.

A key whose pin is at its rule's cap is placed again, and the pin moves where the request lands on another worker under the cap.
For a single request and for a pair's decode side, classic and the engine both write that move where the side is decided.
They differ on a pair's prefill side.

Classic selects a pair's prefill first, and its sticky map moves the pin at that selection (`select_sticky` in `model_gateway/src/policies/registry.rs`).
The pair can still fail behind it, as where the decode's policy declines (`pair_pass` in `model_gateway/src/routers/common/placement.rs`).
The move stays, on a prefill that took no request.

The engine's prefill side places the request again and moves no pin.
A prefill whose partners leave no decode is passed over.
The pin moves where the pair forms, to the prefill the pair formed on and ahead of any dispatch (`Engine::decide_pair` in `engine/framework/pair.rs`).
A decision that forms no pair moves none.

So behind a pair that fails past its prefill's selection, the key's next request finds the pin moved under classic and where it stood under the engine.

Under the `epd` plan the same holds one step later, for a rule with a cap or with none.
Classic assigns a request's encoders behind its pair's selection, and a failed assignment leaves both roles' pins where that selection wrote them (`placed_encode_prefill_decode_workers` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
The engine's encode pass takes back the claims its pair's decision made where an item is shed, queued or finds no encoder (`Engine::decide_encode_pair` in `engine/framework/encode.rs`).

A claim is the pin a decision writes for a key that had no pin to follow.
So behind an encode request that fails past its pair's selection, such a key's next request finds both pins written under classic and none under the engine.
A pin that was moved at the rule's cap stays moved under both.

| Option | Cost |
|---|---|
| (a) The engine moves the pin where the pair forms. | Behind a pair that fails past its prefill's selection, and behind an encode request that fails past its pair's selection, the engine differs from classic on the key's next request, by this decision. Classic's answers do not move. |
| (b) The engine moves the pin at its prefill side's run, as classic does. | The key's next request finds the pin as classic's does. A prefill that is passed over then holds the pin while the decision runs. A request of the key decided in that time follows it there, and the pin is taken back from under that request or stays on a prefill the pair never formed on. |

**Recommendation: (a).**
A pin says where a session's requests went.
A move for a pair that never formed names a prefill that took none.

**As taken.** (a) is on main: the prefill side's run moves no pin, and the pair's decision moves it where the pair forms.
Under `epd` the encode pass takes back its pair's claims behind an item that turns the request away.

### Decision 14: round robin's order across deciding threads

*Needed for:* rule 6 (section 1), for `round_robin` where several threads decide.

Classic's round robin takes one step of its list's counter at every pick over the whole list (`model_gateway/src/policies/round_robin.rs`).
Requests decided on any threads then take the list's workers in one order.
Where every worker can take a request, the picks of two workers differ by one at most.

The engine's round robin takes one step of its list's counter at every pick over the whole list too (`policies/round_robin.rs`), so requests decided on any threads take the list's workers in one order as well, one after the other as the list holds them.
The two start a list at workers of their own: classic starts its first list at that list's first worker, the engine starts each list at a drawn worker.

A pick that finds no worker is an exception.
It hands its turn back (`hand_turn_back` in `engine/in_process.rs`), and the decision behind it draws again where it draws at all (section 5.6).
Where a pick on another thread falls between its two writes, both requests draw one turn: they can go to one worker, and one turn is passed over.
Classic takes a second step of its list where a worker came free behind a pass that found nobody (`select_among` in `model_gateway/src/routers/common/placement.rs`).
The engine's request takes one turn there.

The other form takes a thread's turns of a list in runs: single steps for the thread's first turns, 64 for each worker, and past them a run of the counter's turns in one write, 61 as a rule, played in order.
Between two such writes a pick whose turn the filters keep writes no word that the deciding threads share.
Where several threads decide, the picks then follow no one order: inside a run a thread takes the list's workers one after the other, so two requests decided at one moment can go to one worker while another worker has none.
Where the filters keep every worker and the counter has not wrapped, each worker still takes its even share, to within one pick and one more for each run that is not played out.

| Option | Cost |
|---|---|
| (a) A thread takes a list's turns in runs. | Where several threads decide, the order of the picks differs from classic's: requests decided together can share a worker while another has none, and the even share is bounded as above and not exact. |
| (b) Every pick takes one step of the counter, as classic does. | From their own starts the two agree, with three known exceptions. One is a request that no worker can take (above). One is a retry with no untried worker available, whose list neither a wire nor a rule narrowed: classic steps its whole list once, and the engine's retry takes no turn (section 5.6). One is a ruled pair that names its worker by number and is not held to its rule's workers (section 14's row of `round_robin` names the case). Every pick writes one word that all deciding threads share, and a decision slows as deciding threads are added. |

**Recorded, not decided.** (b) is on main.
The maintainer's answer is open.

### Decision 15: the workers a session's first request reads

*Needed for:* rule 6 (section 1), for a sessions rule that leaves a new key to a round robin profile.

A routing read of a worker moves its open circuit breaker to half-open once the breaker's timeout has passed (`CircuitBreaker::state` in the worker crate).
So the workers a request reads decide when a tripped worker is tried again.

For a key with no pin, classic's sticky map first lists the workers that can take the request, and reads every worker of the list for it (`select_sticky` in `model_gateway/src/policies/registry.rs`).
Then its policy picks.

The engine reads fewer workers where it draws for such a request.
Over a list of 16 workers or more it reads the worker the list's counter points at, with no turn taken.
Where the filters keep that worker, it reads the workers the draw then takes and a worker that another request claimed for the key meanwhile (`Engine::decide_claimed` in `engine/framework.rs`).
Where they keep the worker the draw's own turn lands on too, the decision's cost does not grow with the list.
In the other cases, a worker the filters refuse at either of those two reads among them, the engine reads every worker, as classic does.

So a tripped worker whose timeout has passed turns half-open at any session's first request under classic, and under the engine at the first request that asks about that worker.
An answer can differ.
Behind a session's first request, a failure of an older request on such a worker opens its breaker again under classic and changes nothing under the engine.
A request pinned to that worker is then placed on another worker by classic and on its pin by the engine.

| Option | Cost |
|---|---|
| (a) The engine reads the workers its turn asks about. | A tripped worker is tried again at another request than under classic, by this decision. |
| (b) The engine reads every worker, as classic does. | The two agree. The decision grows with the list: every worker's record is written and filtered before the profile takes its turn. |

**Recorded, not decided.** (a) is on main.
The maintainer's answer is open.

### Decision 16: `least_load`'s count of a request that is never sent

*Needed for:* rule 6 (section 1), for `least_load` where a route refuses a request behind its selection.

Classic's `least_load` credits the worker it picks among several with the request's work at the pick (`decide` in `model_gateway/src/policies/least_load.rs`).
The credit stays until a load report of that worker sampled behind the pick (a worker's history holds 8,192 entries; a full one folds its oldest entry into the one behind it, so a pick past 8,192 keeps its credit), and classic takes no pick back.
So a request that is selected and never sent weighs on its worker until that report.

The engine's counts of sends take a send at its dispatch (section 6).
A request that is never sent enters none of them.

So behind a request that a route refuses between its selection and its send, classic's next picks count that request on its worker and the engine's do not (section 9.2).
An answer can differ until the worker's next report.

| Option | Cost |
|---|---|
| (a) The engine counts a send at its dispatch. | Behind a request that is never sent the engine's picks can differ from classic's until the worker's next report, by this decision. Classic's answers do not move. |
| (b) The engine credits a pick where it is decided, as classic does. | The two agree. A request that is never sent then weighs on its worker in the engine too, until the worker's next report. |

**Decided 2026-11-24: (a).**
The engine's count stays, and a request that is never sent is not counted.

**Turned for a pair's decode alone: (b).**
The decision above weighed a request that a route refuses.
It did not weigh a pair's decode, which a route picks with its prefill and sends one prefill later.
Under (a) that decode stood in no count between its pick and its send, and every pair decided meanwhile read its worker without it.

That cost was measured on a pair route with session keys.
Of two first turns sent within 250 ms, 47.5 percent shared a decode worker, against 29.6 percent under classic.
Where the decode was decided again behind its prefill, so that its pick and its count stood together, 30.1 percent did.
The median first token read 648 ms, 570 ms and 575 ms in the same order.

| A pair's decode | Before the turn | After it |
|---|---|---|
| Enters the counts of sends | at its dispatch, one prefill behind its pick | where its side is issued: at the pair's first decision, or at its decode call |
| Is issued and never sent | is not counted | counts until its worker's next report or the count's time limit, as classic's pick does |

Every other request stays under (a).
A single request, a pair's prefill and an encode side enter the counts at their dispatch, and one that is never sent is not counted.

### Decision 17: the pick among workers that tie at the fewest requests

*Needed for:* rule 6 (section 1), for `prefix_hash` where it places a request by load.

Classic's `prefix_hash` places some requests by load, among them a request with nothing to hash: no routing key, no tokens and no text.
For that request it takes the worker with the fewest requests in flight among those it may use, and of several at that count the first in the order of the list it is handed (`least_loaded_healthy` in `model_gateway/src/policies/prefix_hash.rs`).
Classic's own `least_load` draws among the workers that tie, so that an idle fleet's requests spread (`TIE_EPSILON_SECS` in `model_gateway/src/policies/least_load.rs`).

The engine's profile for `prefix_hash` adds the weighted scores of `consistent-hash` and `least-requests` (section 7).
For such a request `consistent-hash` scores every worker alike, so `least-requests` orders them, and the picker `best` draws among the workers at the best score, from the decision's seed.

So where several workers tie at the fewest requests in flight, classic takes the first of them and the engine draws one.
That holds where the policy itself places: for a single request, and for each side of a pair.

| Option | Cost |
|---|---|
| (a) The engine draws among the workers that tie. | Where several workers tie, the engine's pick can differ from classic's, by this decision. Classic's answers do not move. |
| (b) The engine takes the first of them in its list's order, as classic does. | The two agree. Each request that finds its workers at one count then goes to the first of them. |

**Decided 2026-11-25: (a).**
The engine's draw stays.

### Decision 18: the workers a tree decision reads over a large list

*Needed for:* rule 6 (section 1), for `cache_aware` over a list of more than 32 workers, where it decides in a tree with its `kv-pressure` gate off.

Classic's `cache_aware` reads every worker once for such a decision (`select_worker_scanned` in `model_gateway/src/policies/cache_aware.rs`).
A request that follows no holder of its prefix is placed by load among all the workers it may use.
The mean load a holder's load is compared with is taken over all of them.

The engine's profile for `cache_aware` picks with `best` over a sample of 16 (section 7).
With its `kv-pressure` gate off, the picker draws first over a list of more than 32 workers: at most 32 draws, until 16 workers are kept (`draw_first` in `stages/pickers.rs`).
The host names the request's holders and, while the model's index of cache events holds a block, the list's workers in warm-up, at most 16 of each, and they join the drawn ones (`join_named` in `engine/framework.rs`).
The stages score those workers alone, and the mean load is the drawn workers'.

So over more than 32 workers a request that follows no holder goes to the best of the drawn and the named workers, where classic places it among all.

A request with a holder can differ too.
The spill gate weighs the holder's load against the mean of the drawn workers, where classic weighs it against the mean of all.
And the host names at most 16 of the holders, by a draw where the match names more.

At 32 workers or fewer both read every worker.
Both do too where the gate is on, a `spread` or a `ceiling` of `kv-pressure` under 1: that gate reads every worker.
The engine does too where a draw gives no pick.
One request reads fewer, from 16 workers on and with the gate off: a request that names holders or warming workers and is held to places, a third of its list or fewer, has the workers at its places read and no other, as under every profile that draws.
Any other request held to places has every worker read.
Where classic decides by events over more than 32 workers with its gate off, it draws 16 workers the same way (`FLEET_SAMPLE` in `model_gateway/src/policies/cache_aware.rs`).

| Option | Cost |
|---|---|
| (a) The engine reads the drawn workers and the named ones. | Over more than 32 workers the engine's pick can differ from classic's, by this decision. A decision made from a draw scores at most 48 workers, however long the list. How far the two picks differ in load on a real fleet is not measured. |
| (b) The engine reads every worker, as classic's tree decision does. | The two read the same workers. A decision then reads one record for each worker, 512 at 512 workers, and that cost is not measured. |

**Decided 2026-11-26: (a).**
The engine's draw stays.

### Decision 19: a worker whose card states a context window of 0

*Needed for:* rule 6 (section 1), for a found worker whose card states a context window of 0 itself.

The gateway's own route holds a gRPC worker to the window of the card of the model asked (`bound_window` in `model_gateway/src/routers/grpc/common/stages/context_length.rs`).
A card that states a window of 0 holds no request there whose prompt has a token.
The gateway's fill of a card writes no window of 0.
Where a card states no window it reads the worker's label, and it reads a label of 0 as none (`card_from_labels` in the worker crate).
A card given with a window of 0 keeps it.

The engine reads a row's window of 0 as none stated, as the contract's block says of its field: the worker takes a request of any size (`Demands::unmet_by` in `engine/demands.rs`).
The controller's reading of a worker it finds follows it: a card that states 0 counts as one that states none (`worker_host/found.rs`).

So a card that states 0 itself gives its worker's row no window under the engine, where the gateway's route takes no request whose prompt has a token.
A standing row's window stays, and a replacement by id states none.
With none stated, the worker takes a request of any size.

Under either answer the range's top parts them too.
A prompt of 4,294,967,295 tokens that scores a position needs one token more than a demand can state.
Stated as the largest number, the demand is met by a worker of that window, and the gateway's route refuses the request.

| Option | Cost |
|---|---|
| (a) No field: a window of 0 states none. | The two differ for a card that states 0 itself, by this decision. The gateway's fill writes no window of 0: such a card was given with it. |
| (b) The wire's field gains presence, and the engine's fact a third state. | The two agree for that card. The contract's field, its generated type and a public field of the engine change: a marked break for a card given with 0. |

**Decided 2026-12-03: (a).**
A window of 0 states none.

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
