# Grand Central: the design of the policy document

Section 3 of [the design](design.md), on a page of its own: section 3 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 3. The policy document **[partly]**

Section 14 names the parts of it that are on main in part, each with what is missing.

**The target design changes this shape, and it is not built yet.**
[The target design of the policy spec](design-target-spec.md) is section 17 of the design, and [its table](design-target-spec.md#what-changes-against-main) lists each difference to main.
It turns four things that this section states as main has them:

- The blocks `overload` and `sessions` leave the binding.

- The filters `not-overloaded` and `has-room`: one filter, `has-capacity`, takes their place.

- The two documents of section 3.2, which name those filters.

- The document that the routing settings build, in section 3.3: it writes the same fields.

Every record, document and table below is main's.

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
    pub sessions: BTreeMap<String, SessionsSpec>, // the sticky rules, each under a name
    pub admissions: BTreeMap<String, Admission>, // the admissions a binding can name
    pub tenants: BTreeMap<String, TenantSpec>,   // the tenant ids a binding or canary can name,
                                                 // each with its priority and its cap, where written
    pub plans: PlansSpec,                        // rules of the prefill-decode plan
    pub bindings: Vec<BindingSpec>,              // in order; the first match wins; an empty
                                                 // list binds a lone profile under the `single`
                                                 // plan alone, and is refused beside several
                                                 // profiles
    pub explain: ExplainSpec,                    // which decisions are kept to be explained:
                                                 // every Nth
}

pub struct ViewSpec {
    pub headers: Vec<String>,                // request headers a stage may read
    pub block_size: Option<u32>,             // token block size until a worker publishes one
    pub boundaries: Vec<u32>,                // token positions for prefix keys
    pub max_block_hashes: u32,               // most block hashes a request carries
    pub max_report_age_ms: Option<u64>,      // oldest load report the stages may use
    pub labels: Vec<String>,                 // worker labels a stage may read
    pub zones: Vec<String>,                  // zones a stage may tell apart
    pub engines: Vec<String>,                // runtime families, written `runtimes`
    pub routing_key: Option<RoutingKeySpec>, // where every binding's requests read their routing key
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
    pub profile: Option<ProfileNames>,       // one name under `single`, a map by side otherwise
    pub plan: Option<PlanName>,              // `single` (default), `pd-pair` or `epd`
    pub labels: Vec<String>,                 // the labels of the view each worker must carry
    pub overload: Option<OverloadSpec>,      // the overload switch (`enabled`) and shed word (`shed_when_all_vetoed`) of these workers
    pub sessions: Option<String>,            // the name of a sticky rule under `sessions`
    pub shadow: Option<ShadowSpec>,          // a second profile run for comparison only
    pub canary: Option<CanarySpec>,          // a second profile that decides a share of the requests
    pub profile_override: Override,          // whether a request may name its profile (`override`)
    pub admission: Option<String>,           // the name of an entry in `admissions`
    // what of an admission and of a canary is built: section 14
}

pub struct Match {
    pub model: String, // an exact id, `prefix*`, `*suffix` or `*`
    // The five fields that read a fact of the request (section 14):
    pub prompt_tokens: Option<Bounds<u32>>, // the prompt's size, a closed range
    // its estimated uncached tokens, a closed range, where the host's engine takes the estimate
    pub uncached_tokens: Option<Bounds<u32>>,
    pub tenant: Option<String>,             // an id listed in `tenants`
    pub priority: Option<Bounds<i32>>,      // a closed range of bands after the tenant's cap
    pub header: Option<HeaderMatch>,        // a header of the view: present, or one value of it
}
```

A single request passes over a binding of `pd-pair` or `epd`.
The first match in document order wins.
The spec states its key sources once under `view.routing_key`, and every binding reads them.
Without that block, a binding reads its sessions rule's headers, or reads no key where it has no rule.
A binding may list labels of the view under its own `labels` key.
The engine over worker lists holds each request to the workers whose rows carry every label, as places of the request (`Constraints::places`), behind the one call the function that decides a made single request makes and ahead of every way that decision runs (`engine/in_process/binding_labels.rs`).
Such a request is made, but for one place.
A binding that asks nothing but its labels is decided by one pick where the call that places a request states it (`InProcess::place`), under four of the crate's own pickers.
Under round robin the pick is the next turn of the list's cut (its workers that carry the labels), a rotation that a whole decision held to those workers turns too while it keeps them all.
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
A labelled encode request whose decode's side alone reads a number counts it so too, among the lent decodes that its encode pass admits (`Scratch::hold_counted_to_vision`).
The validator takes the field under every plan, over a catalog that says its host holds labels (`StageRegistry::holding_labels`): the stock controller's and the SMG gateway's.
A binding that says `override: allowed` lets a request name the profile that decides it.
The validator takes that field in the build of a host that says it hands names (`StageRegistry::naming_profiles`), and refuses it in any other.
For each profile the binding could name, the engine holds the document with that binding's profile written as that one, the *held document* of that name, over the same stage objects and the same session table.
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
The frame states it (`DecideRequest.named_profile`) over a session of protocol 3 ([a gateway's session](guarantees.md#a-gateways-session) says which protocols a session takes).
A pair's decode call states it again, by the number its placement kept.
The controller decides a named frame under the document its engine holds for the name.
A host reads the name from a header of its own naming by one call of the engine (`InProcess::named_profile`): an SMG gateway names the request header `x-smg-policy-profile`.
The call reads the header under a document that says `override: allowed`, and under no other (`InProcess::takes_profile_names`).
It hands a value longer than a frame carries on as the name of no profile, so the host's own engine and its controller answer such a request alike.
A named request reads what its profile reads.
So for such a binding the engine's `needs_for`, `needs_for_phase` and `needs_rows` hold every profile's needs.
Under a document a binding of which states a fact of the request, the binding a name stands in is the one that takes the request.
The call asks the model first.
Where no one binding answers for the model, it finds the binding by what a match reads of the request: the prompt's size, the tenant, the priority band and the headers the view shows.
It makes no request for that.
It looks only under a document a binding of which says `override: allowed`: under any other the name is ignored, and the call decides as it does for a request that names none.
The decision finds the same binding again under the held document: the two documents differ in that binding's profile alone, and no field of a match reads a word a profile makes.
A `pd-pair` binding or an `epd` binding of such a document can say `override: allowed` too.
A held document writes the name on that one binding's two sides, and the bindings one model's requests can take may name a decode profile each.
Beside a pair's canary `override: allowed` stands too: a held document writes no canary on its binding, so no canary draws a request that names another profile.
A sessions rule that says `issue_session_id` has a request that brings no key issued one.
The id is one more source of that binding's key alone, read behind the spec's own under a name no request header bears: `ISSUED_SESSION`, a colon and the header the id comes back under, as in `:session:x-session-id`.
An issued key names that source.
A host that issues ids lends each request a value (`engine::IssuedSession`, in `PlaceRequest::issued_session`).
The engine asks it under that name alone, and it answers an id derived of the host's own id of the request.
The rule pins the id as it pins any key.
A request that is lent no value holds none under the name.
The id is no draw: one own id is one session id at every call.
The validator takes `issue_session_id` in the build of a host that says it issues ids (`StageRegistry::issuing_session_ids`), and refuses it in any other.
There it refuses `issue_session_id` beside a rule with no expiry (`ttl_s: 4294967295`): the pin of an id that never comes back would not leave the table.
An SMG gateway says that it issues ids.
The stock controller says so by its clients' word: it issues none, and a frame states the issued id as its request's key.
The engine walks the bindings of a document where `WALKED_ID_BINDINGS` of them or fewer name an id.
Of any other it keeps a table of the ids its bindings name: a request's id finds its own bindings there.
The engine then reads those bindings and the patterns' alone, in document order, up to the first that matches.

A binding may also state a fact of the request: the prompt's size (`prompt_tokens`), its estimated uncached tokens (`uncached_tokens`), the tenant, the priority band or a header.
It then takes a request where every field it states holds, and the first binding that takes a request decides it.
The estimate is matched under a host whose engine takes it: the placing calls do, and their sum says so (`StageRegistry::asking_by_placing_calls`).
The call that places a request takes one estimate for the match, where the request's facts are first stated (`Made::held_tokens`).
It is the prompt's size less the deepest prefix that a worker of the request's list holds by the model's index of cache events (`overlap::deepest_held`).
A pair's list is its prefill list: a prefill computes the prompt, and no decode is asked.
The facts state that prefix as a count of tokens, in whole blocks of the size that the call hashes by, and the match reads the estimate off it (`RequestFacts::uncached_tokens`).
The count is kept with the call's hashes of the prompt, so a match that found its binding by it finds that binding at every later statement of the request.
A ticket that an admission holds the request on keeps the count too, in the engine's file of tickets, from its issue to its end (`Tickets::held_tokens`).
The call that places the request again with its ticket states that count and asks no list, so it finds the binding whose admission issued the ticket, whatever block size it hashes by.
A pair's lease keeps the count while the pair's decode stands chosen, as a count of blocks (`DecisionGuard::held_blocks`).
The decode decided again states that count in its own call's block size and asks no list, so its decision finds the binding that the pair's first decision found while the model's block size stands.
Such a document hashes every prompt whole, and none of its requests is picked or drawn ahead of its making.
A tenant is compared by its fingerprint, and by its text where the request holds the text.
A header is found by its place in `view.headers`.
A tenant match needs `StageRegistry::stating_tenants` on the host's catalog.
Every catalog takes a priority match.

The standalone controller declares `stating_tenants` over every catalog it is bound over.
It takes the tenant from its client's frame and checks no caller.
A frame that states no tenant is of none.
A gateway sends the priority its request asks for in the frame, before the cut.
The controller only applies its [tenant's cap](policy-spec.md#tenants), including when the number is 0.

The engine of a document that states such a field keeps a table with no place in it.
Each lookup misses that table, as the lookup of a model no binding names does, and the miss reads the bindings in document order with the request's facts.
A lookup that finds its binding under any other document runs none of that, so such a document pays nothing for the fields.

A host's list of one model's workers keeps the bindings its model's requests can take, where each asks a prompt's size, a band or nothing.
Every priority match reads the cut band.
A plain request of that model that is placed ahead of its maker is then asked by the kept bindings alone, so the document's other bindings cost it nothing.

A host also asks some things of a model alone.
They are answered where one binding takes the model's every request.
Where the model's first binding states such a field, `needs_for` answers the union over the bindings its requests can take, and `place_for` says that no pick alone decides the place.

The first profile that reads holders supplies the model's `affinity_rows_cap` and `warm_up_rule_for` at that phase.
All profiles that share a table must read the same rows.
For `single` bindings, a host that uses the placing calls can keep a table for each set of rows.

Under a `single` binding whose canary profile alone reads who holds a prompt, the same questions answer for the canary's profile.
The binding's own profile reads no holder there, so the list's one table is the canary's.
`Engine::decide` asks no canary, so a host that decides by it names no rows there, and the lookup `overlap::decide` names no holder.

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

A `pd-pair` binding's `canary` stands beside a fact of the request that its `match` states, and so does an `epd` binding's.
Each binding's canary takes its own pairs at their first decision.
An encode request's pass asks the canary of the binding its request takes, for its pair and for the profile that places its items.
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

Under `pd-pair`, each side's first binding that reads holders determines how the host reads its table before a request arrives.
At the first decision, the matched binding's prefill profile or its canary determines whether to read the column and report overlap.
If the deciding profile reads no holders, the host skips the prefill column and tree and records no prefill send.
The decode side uses its own table, including when the host asks for a decode again.
Every host still refuses holder reads on `epd` sides beside a request match.

The spec's routing key stands there under a binding of either plan, under every host: each of a pair's two decisions reads the key off the sources of the binding its own request takes, and an encode request's pass reads it so too, for its pair's sides alone: an item's own key picks its encoder.
A side whose profile reads the hash ring is refused there on a binding that names a canary, the binding's own side and its canary's: no case of this build holds a ring side on such a binding.
On a binding that names no canary such a side is taken, beside another binding's canary too: what answers the ring's question for such a model names the model's first such profile on a side too, a pair's decode side among them, or, where the model's bindings read the ring by two rules, such a profile of the request's own binding.
A pair that other canary took walks the ring where its decode is decided again under such a binding.
`override: allowed` is taken there on a binding of either plan, beside a canary too: the profile a request names decides both sides of its pair.

A binding of either plan matches by priority under every catalog and by tenant under a host that states tenants.
A binding of either plan may name a sessions rule: each of a pair's decisions reads the rule of the binding its request takes, and so does an encode request's pass.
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
    profile: { prefill: prefill, decode: decode }
```

### 3.3 From routing flags to a document

A user who never writes a document still gets one.
The crate turns the routing settings into the document they mean.
The settings include the policy name and its options, the mode, the overload switch and shed word, and the sticky-session options.

```text
routing settings ──> RoutingSettings::policy_document() ──> PolicySpec ──> gateway adds tenant caps ──> validate ──> AppliedSpec
                     (document/routing_settings.rs, a pure function)
```

Each of the ten policy names has a preset.
The presets are in `policies/<name>.rs`, and section 7 lists them.
A ring preset writes its sources under `view.routing_key`, and the `manual` preset names its header in its binding's sessions rule.
The gateway's settings name one list of key sources across all bindings.
The rings and the sticky override write that list in the view.
The `manual` policy names its headers in its rules while they are plain headers and no other policy's side reads them.
The settings refuse two keyed policies whose sides need different lists in the same spec.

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
It also mounts its three-sided router, the one for encode, prefill and decode workers, in every mode, and a model with an encode pool goes to it.
So the first binding plans an encode side beside the pair's two.
Where that plan of three sides has no document, the settings say what they said before it, and an encode request meets no binding with an encode side.

A value the document holds once for every side is among the settings that do so, as a cache block size, where a pair mode's main policy names another than the pair's sides.
The sticky override is not.
Its rule stands on the binding of three sides, where it places the pair's two sides, each by its own session, and no item: the gateway's routers share one sticky map, which pins a key a role at a time and has no role for an encoder.
The binding of every other request names the override's rule too, where the override places its requests.
The encode mode's own binding names it the same way, so a gateway in that mode starts under the override.

Where the controller's check refuses the document of three sides, the pair binding stands ahead of the binding of every other request, each with the rule.
Where the check refuses that document too, the mode's own binding stands alone, and in a pair mode a single request is then refused.
The override's rule reads no block: the document keeps under it the one size it has without it.

The manual policy on a pair's two sides runs under the `epd` plan: its sessions rule places the pair, and an item goes to its encoder by its side's policy.
On one side of the two it runs under that plan too: the rule names that side, and the other side is its own policy's.
Beside a main policy the sticky override places, the manual pair keeps that plan under its own rule, and the main policy's binding behind it takes the override's rule.
The override's header list then holds the routing key header, or the settings are refused by that setting's name, as they were.

In a gateway of one router the second binding of a prefill-decode mode is there for one request, the call that only counts a prompt's tokens.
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
A controller keeps its own prefix ring, and places on it a frame that does not state where its prompt's heads stand on its gateway's ring (section 8.1).
That ring reads a key in the request's blocks, hashed by the size its model's workers state.
There a size above the ring's depth leaves no key, and the next stage places it.
A frame that states those places is placed on the controller's lay of its gateway's ring, which reads no block.
The settings name the size only where each of those depths holds no more blocks of it than a request carries (`view.max_block_hashes`, 4,096 at every size).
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
Every document it checks is checked over that catalog: its start's, a worker label's and the launcher's print, the document that `--print-policy-spec` writes out.
It lends the ring on every road to the engine: a single request, a pair, three sides, a later attempt and a decode asked again.
A library host that says no word is answered as it was, and so is a controller.
Its own prefix ring still places a frame that states no place of its prompt's heads.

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
The page of the stages holds that stage's rule for this flag and for `--overlap-decay` below, for a spec's author ([`prefix-affinity`](stages.md#prefix-affinity)).
The stage then draws as classic does (`model_gateway/src/policies/cost/default.rs`).
The draw weighs every holder, as classic reads each one under a temperature.
The stage says so (`Scorer::weighs_every_holder`), and its profile keeps its sample and is named every holder.
A request that no more workers hold than the sample is decided over the rows drawn and each holder, as classic reads its sample and each holder.
A request that more workers hold reads the pool whole: there a holder costs less than behind a draw.
Classic tempers the overlap alone, among the workers that hold the request's prefix.
A holder weighs `exp((held - deepest) / (spread * temperature))` by the blocks it holds, where the spread is the deepest match less the shallowest.

The holder drawn names its match.
Every holder of that match stands first under the spill gate, the stage's limits `spill.abs` and `spill.rel`, and the load settles among them with no draw.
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
Into the view it writes only headers the view does not list yet, and the spec's routing key where its policy reads one.
Its keyed side reads the one list of key sources that the settings' other keyed sides read, or names no source, or the settings are refused.
Where a label needs the key in the view, the manual policy's rules read their headers from that block too.
A `manual` label adds its key's headers.
A label whose policy the sticky override places adds the override's headers to `view.headers`, even beside a main policy of `consistent_hashing`.

Section 5.1 keeps every profile across changes confined to `view.headers` and `view.routing_key`.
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
The view's `routing_key` may be null.
A binding's `profile`, `plan`, `overload`, `sessions`, `shadow`, `canary` and `admission` may be too.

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

A table can say which tenants the program serves (`StageRegistry::resolving_callers`).
The validator asks it after the judge and before checking the document's content.
It refuses an id in `tenants`, a binding's tenant or a canary's tenant that no request of the program has, in the program's own words.

**[built]** One default method is shown, `balances_load_against_affinity`: a scorer of a program's own that weighs load against affinity must answer it, because a pair's lift rests on it: the decision of its prefill with the overload filter lifted.
A scorer that answers yes places a request by who holds the prompt's beginning, and a gate of its own bounds where it sends the request by the workers' load: `prefix-affinity` moves a request off that worker once it is loaded well past the others.
Under a binding that steers, one whose `shed_when_all_vetoed` is false, a pair's prefill profile with such a scorer is decided with the overload filter lifted, so a prompt stays on the prefill that holds its beginning while that worker is over its thresholds.
The lift rests on that answer alone, as classic's rests on its policy's answer of the same name: `LoadBalancingPolicy::balances_load_against_affinity` (`model_gateway/src/policies/mod.rs`), read where `select_pair` places a pair (`model_gateway/src/routers/common/placement.rs`).
`prefix-affinity` answers yes by its spill gate, and `warmup-slice` by its fewest-in-flight gate.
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
