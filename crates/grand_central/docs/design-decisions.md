# Grand Central: the design's decisions

Section 15 of [the design](design.md), on a page of its own: section 15 and its parts are below, and any other section number names a section that `design.md` holds or points to.

## 15. Decisions

Each is the maintainer's.
Work inside the crate goes on where a decision is not needed for it.

All twenty-one at a glance.
An answer can be as short as the numbers with their letters.
The last column says what of each is on main, and names the option that stands there.
Its marks are the design's three: **[built]** is on main as described, **[partly]** is on main in part, and **[planned]** is not on main.

| # | Decision | Recommended | Needed for | On main |
|---|---|---|---|---|
| 1 | The name of a cache partition | (a) the host hands the entry already named | the host's two trees, read for `cache_aware` (both trees' entries are built) | (a) **[built]** |
| 2 | Recorders for the sheets that are missing | (a) new recorders beside classic's code, for the ring, the sticky override and `least_load`; (b) a crate test that names classic's rule, for `round_robin`, `random` and `passthrough` | proof against classic for those policies | (a) **[partly]**: recorders for the sticky override, for `least_load` and for `round_robin`'s turns |
| 3 | The hash ring | (a) the host lends its ring now; (b) one shared ring with the controller's switch | `consistent_hashing` and `prefix_hash` | (a) **[built]**; (b) **[planned]** |
| 4 | Where a placement stays during a request | (a) inside the load guard | the gateway's integration (stage 3) | (a) **[built]** |
| 5 | How the controller comes onto the one engine | (a) whole, in one switch | stage 4 | **[partly]**: in steps, a single request first, then a pair and an encode request |
| 6 | No answer in time under a controller | (b) the gateway decides by itself with the same engine | stage 5 | (b) **[built]** |
| 7 | Shadow and explain | (a) built on the kept engine before the old one is deleted | stage 4 | (a) **[partly]** |
| 8 | User stages in WebAssembly and over gRPC | (a) left as library code | nothing now | (b) **[partly]**: the `plugins` block, through a plugin its host loaded; a stock program's own list of plugins **[planned]** |
| 9 | The gateway's options | three with stage 3, the address and TLS options with stage 5 | stages 3 and 5 | **[built]**: the first four, the address, the root's file, and the client certificate and key |
| 10 | What the controller needs in the worker crate | one list type, and a load monitor that can be stopped; the other worker facts are kept beside the object; recommended: one set of overload thresholds for each worker | stage 4 | **[built]** |
| 11 | The crate in CI and in the published set | closed inside the crate: the feature `controller` takes the engine's feature; (a) out of the published set until stage 3, and as it went (b): the crate stayed in it | CI's run of the kept engine's tests; stage 0 | **[built]**: `controller` takes the engine's feature, and (b) for the published set |
| 12 | The last report of a worker whose load call fails | (a) the engine alone reads it, about 40 seconds at most at the default poll | rule 6, for the documents whose stages read load reports | (a) **[built]** |
| 13 | Where a capped sessions rule moves a pair's prefill pin | (a) where the pair forms | rule 6, for a pair under a sessions rule that states a cap, and for an encode request under a sessions rule | (a) **[built]** |
| 14 | Round robin's order across deciding threads | recorded, the answer is open: (b) every pick takes one step of the counter | rule 6, for `round_robin` where several threads decide | (b) **[built]** |
| 15 | The workers a session's first request reads | recorded, the answer is open: (a) the workers its turn asks about | rule 6, for a sessions rule that leaves a new key to round robin | (a) **[built]** |
| 16 | `least_load`'s count of a request that is never sent | decided: (a) the engine counts a send at its dispatch; turned for a pair's decode alone: (b) it is counted where its side is issued | rule 6, for `least_load` where a route refuses a request behind its selection | (a) **[built]**; (b) **[built]** for a pair's decode |
| 17 | The pick among workers that tie at the fewest requests | decided: (a) the engine draws among them | rule 6, for `prefix_hash` where it places a request by load | (a) **[built]** |
| 18 | The workers a tree decision reads over a large list | decided: (a) the engine reads a draw of 16 and the workers its host names | rule 6, for `cache_aware` in a tree over more than 32 workers, with its `kv-pressure` gate off | (a) **[built]** |
| 19 | A worker whose card states a context window of 0 | decided: (a) a window of 0 states none, and such a card gives its worker's row no window | rule 6, for a found worker whose card states 0 itself | (a) **[built]** |
| 20 | The requests that the KV limits leave to load | decided: (a) the engine judges the worker a request would follow, under every document | rule 6, for `cache_aware` where `--balance-token-usage-threshold` or `--overload-token-usage-threshold` is under 1 | (a) **[built]** |
| 21 | An encoder over its thresholds beside an open one | decided: (a) the engine keeps the encoder overload veto while any encoder is open | rule 6, for an `epd` binding that steers, where an open encoder serves no pair classic can place | (a) **[built]** |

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

- Gateways and controller must be built with the same stages.

- The gateway decides without load reports and cache events, over a worker list that no longer changes: a worker that dies meanwhile is seen by the gateway's own failed requests only.

- The controller's in-flight counts miss a request that a gateway placed by itself: its dispatch message names no worker.

**Recommendation: (b).**
The contract was written for it: it has a push of the document "for every fallback engine".

### Decision 7: shadow and explain

A document names a shadow under a binding's `compare`: a second profile whose decisions are only counted.
The engine runs a single request's shadow, and counts as skipped one that reads affinity rows of its own.
Inside a lent placement map a head stands by the live profile's test of a worker.
So a shadow that reads the live rows is counted as skipped too where the engine cannot tell that both profiles hold a worker to one test.
The rule is of a request that reaches a boundary of the map.

The live and shadow profiles must agree on `session_key_keeps_overloaded_owner` after defaults apply.
They must list the same built-in filters, or both skip the test of a holder.
The engine cannot establish this when it calls each filter separately, as under an operator's own room rule.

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
A gateway shows them at each scrape of its metrics endpoint, as the series `smg_policy_compare_decisions_total`.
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
The canary profile decides over what the binding's own profile is handed, so the validator takes it where that is what it would be handed live: the same affinity rows or no column.
On a binding of one profile it may read two things of its own.
They are affinity rows behind an own profile that reads none, and a hash ring by a place of its own.
A canary profile that is named rows behind an own profile that reads no affinity column holds the place's holders alone (`Canary::holds_alone`).
A host keeps one table of a list's holders and no second one, and reads it there by the canary profile's cap, ruling and record (`Engine::holders`).
A request the canary takes is named its holders from that table and its send is kept there.
A request the canary leaves is the binding's own profile's: it is decided by the form of a request that is named none, states no overlap and writes no record.
So the canary profile learns of the sends it decided, and of every other prompt from the workers' cache events alone.
A host that brings its own decision asks no canary (`Engine::decide`).
So the lookup's own entry (`overlap::decide`) names no request of such a place its holders.
The engine's own decision asks its canary ahead of the lookup.
Such a canary is refused beside a shadow.
A shadow on its binding is asked by a form that names every request.
Another binding's shadow of the same model may keep the record of sent prefixes for itself alone.
It is refused on a pair's side and in a document that matches by a fact of the request.
So is a canary profile that reads the rows another way than the binding's own profile.
It may read a hash ring by a place of its own too.
That is another form than the binding's own profile, another depth of the prefix form, or a ring behind an own profile that reads none.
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
An `admission` switched on with unscheduled `load_limits` runs in an SMG gateway, in the standalone service and in a host that links the library.
With a written `scheduler` it always enforces and runs in a host that says it holds requests: such a host that links the library, and an SMG gateway whose priority scheduler is off.
The standalone service takes a written `scheduler`: an ask that says its host holds requests takes a ticket there, and any other ask is shed where it would be held.
On an `epd` binding it takes one too: a frame with an item takes a ticket there.

A `pd-pair` binding names its canary's profiles by side (`canary.profile`), as it names its own, and a side left out keeps the binding's profile.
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
The client certificate and its key came next (`--grand-central-client-cert-path` and `--grand-central-client-key-path`), presenting the gateway's certificate for mTLS to the controller.
A fourth option of section 9 came later: `--check-policy-spec` (section 9.3).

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
  A controller refuses a document whose bindings disagree on it, by the path of the first binding that differs from the first, at every pass of its document door: a start, an apply, a dry run and a leader's generation that a standby follows.
  At a standby's restore the snapshot's rows are built ahead of its generation: where that generation moves the word, a row it changes is built twice.
  A worker's own thresholds veto either way.

### Decision 11: the crate in CI and in the published set

**How does CI run the kept engine's own tests?**

*The fact:* the kept engine compiles only under the feature `in-process`.
The feature `controller` takes it.
The first of CI's four test lines of the crate in `scripts/ci_rust_tests.sh` enables `follower` and `controller`, so that line runs the cases behind `in-process` and the test target `caller`.

| Option | Cost |
|---|---|
| (a) The crate's default build includes the feature: one line in the crate's manifest. | Measured: two of CI's four lines then run the 82 cases, in under a second more. But a default build of the crate goes from 147 to 272 packages, the controller's image and three bench workflows then build the engine in, and two READMEs become wrong, one of them outside the crate. |
| (b) CI's first test line names the feature: one line in the script, outside the crate. | That line builds the same 364 packages with it and without it, and nothing else builds differently. |
| (c) The crate's test-only dependency on itself names the feature: inside the crate, and no product build changes. | But every build that takes the crate's test-only dependencies then builds the engine too: CI's two lines that test one feature alone, the lint of `operator` alone, and the three bench workflows that (a) names. Not measured. |

**As taken.**
Closed a fourth way, inside the crate: `controller` takes `in-process` and `worker-host`, the two features the controller's switch (section 10.2) builds on.
A build with `controller` or `follower` then compiles the kept engine and the worker objects, and a controller built with `controller` alone keeps worker objects as the stock binary does.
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
At that poll the worker's report is no longer live, and classic's reads skip it.
Classic then scores the worker as one with no report: `least_load` starts it from the score of its best reporting peer.
So a worker that had stated a full queue can be drawn again at the first failed call.

The worker's entry stays, and a report whose running or waiting work was sampled in the last 30 seconds stays eligible for scoring.
The kept report ends when the worker's load call answers again, when a load record of the worker arrives on its event stream, and when the worker leaves or is no longer ready.
It ends no later than the first poll finding the report or that work 30 seconds old: at the default 10-second poll, about 40 seconds after that sample.
One read gives it for a worker object, `LoadSnapshot::report_or_kept_for_worker`, and the engine's signal cells and every row but a decode worker's take that read.
A decode worker's row takes `LoadSnapshot::decode_report`, which gives the same report with the row's decode position.
Both answer only for the worker object that produced the report, so a worker restarted at the same URL reads no report of its last life until the monitor publishes its own.
Classic's reads, `LoadSnapshot::report` and `LoadSnapshot::get`, give no kept report.

So while a report is kept, the engine and classic can answer differently under the same routing flags.
The engine charges the worker its last report and every request sent to it since that report's sample.
Classic scores it as a worker with no report.

| Option | Cost |
|---|---|
| (a) The engine alone reads the kept report. | Classic's answers do not move. With the option on, a worker whose load call fails while it serves is charged its last report for up to about 40 seconds at the default poll, and can be under-used that long. In that window the engine differs from classic, by this decision. |
| (b) Classic's reads take the kept report too. | The two agree. Classic's answers change for every policy that reads a report. |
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
Where the filters keep that worker, it reads the workers the draw then takes and a worker that another request claimed for the key meanwhile (`Engine::decide_claimed_with` in `engine/framework.rs`).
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

**Decided: (a).**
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

**Turned for a controller's single request too: (b).**
A gateway that asks a controller for each placement tells that controller the dispatch a round trip behind its answer, about 0.5 ms.
Under (a) the single stood in no count for that round trip, and every request decided meanwhile read its worker without it.
Behind a worker's report that still reads the requests that just ended, nothing else stated it.

That cost was measured with four engines behind a controller and closed-loop clients of one output length.
Their requests end on the same decode step, so two or more new requests reach the controller 0.0 to 0.2 ms apart, and each went to the same least-loaded engine.
The first token's 99th percentile read 20 to 35 percent above llm-d's at 4 to 16 open requests an engine, though its median read below.

| A controller's single request | Before the turn | After it |
|---|---|---|
| Enters the counts of sends | at its dispatch, one round trip behind its pick | where it is issued, on the pick's first target, at the share of its prompt that target holds |
| Is sent to another target than its pick's first | is counted there | is counted there too, and its issue counts on until the first target's next report |
| Is issued and never sent | is not counted | counts until its worker's next report or the count's time limit, as a pair's decode does |

The turn holds under a document whose admission states no load limit, not even a report-only one.
Under a load limit the engine ends sends, and a later `sent.` limit trusts those ends.
A single counted at its issue and released unsent would then stand live until its worker's next report.
So under a load limit, or behind a reload that superseded the decision, a single stays under (a); rate limits alone keep the turn.
A spec of draws of two under report-only limits ([admission-spec.md](admission-spec.md) names its terms) ends none, and a later `sent.` limit starts from zero behind it; its singles still stay under (a).

A prefill or decode frame that stands alone under a plan that pairs no side of its phase carries a single's lease and follows the same rule (if a host holds a standalone decode across prefill, it behaves as a pair's decode does).
A request placed in the gateway's own process stays under (a) as well: its guard tells the dispatch where the guard is made, with no round trip.
A pair's prefill and an encode side stay under (a).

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

**Decided: (a).**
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
| (b) The engine reads every worker, as classic's tree decision does. | The two read the same workers. A decision then reads one record for each worker, 512 at 512 workers; the full-pass cells of [`grand-central-perf`](../../grand_central_perf/README.md) measure that cost. |

**Decided: (a).**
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

**Decided: (a).**
A window of 0 states none.

### Decision 20: the requests that the KV limits leave to load

*Needed for:* rule 6 (section 1), for `cache_aware` where `--balance-token-usage-threshold` or `--overload-token-usage-threshold` is under 1.

Classic's `cache_aware` reads the two limits over the whole pool (`is_kv_imbalanced` in `model_gateway/src/policies/cache_aware.rs`).
Where the fullest worker is over `--overload-token-usage-threshold`, or is more than `--balance-token-usage-threshold` above the emptiest, it places every request by expected wait.
No request then follows its prefix, and no warming worker gets its share of the misses.

The gateway's document writes the two flags into `kv-pressure` as `ceiling` and `spread`, and the engine judges each worker by them (`past_kv` in `policies/cache_aware.rs`).
Where a worker that `prefix-affinity` would prefer for a request is past a limit, load places that request.
Every other request follows its prefix as if the limits were off, and `warmup-slice` passes over the workers past a limit alone.

So while one worker is past a limit, the two differ for a request whose prefix a worker under both limits holds, and for the share of the warming workers.
With a ceiling of 0.82, three workers at 0.90, 0.30 and 0.20, and a prompt that the second alone holds, classic places the prompt by load and the engine keeps it on the second.
Where no worker is past a limit, or the worker the request would follow is past one, both do the same: the first follows the prefix, the second goes by load.

| Option | Cost |
|---|---|
| (a) One rule for every document: the engine judges the worker a request would follow. | While a worker is past a limit, the engine's pick can differ from classic's, by this decision. New conversations whose prefix one worker under the limits holds go to that worker until the spill gate's count of requests stops them. |
| (b) A pool-wide mode of `kv-pressure`, written for the documents that the flags mean. | The two agree. One worker past a limit then costs all others the prefixes they hold, and the same limits mean one thing in a gateway's flags and another in a written document. |

**Decided: (a).**
The engine's rule stays, and the help of both flags says what each means under `--grand-central on`.

### Decision 21: an encoder over its thresholds beside an open one

*Needed for:* rule 6 (section 1), for an `epd` binding that steers, where an open encoder serves no pair classic can place and an overloaded one does.

With overload shedding off, the encode pass lifts the encoder overload veto only where it left no encoder open (section 5.6, step 8).
In a model with two encode classes, one open encoder keeps the veto on every overloaded encoder.
Where that open encoder serves no usable prefill and decode pair, the engine answers 503 `no_available_workers` while classic places the request on the overloaded encoder's healthy pair.
Where the open encoder serves a prefill under a liveness doubt while the overloaded encoder serves a healthy pair, the engine takes the doubted pair and classic takes the healthy one.
The test `an_encoder_over_its_thresholds_beside_a_healthy_one_is_taken_by_classic_alone` in `model_gateway/src/routers/grpc/common/stages/worker_selection.rs` holds both cases.

| Option | Cost |
|---|---|
| (a) The engine keeps the veto while an encoder is open. | A 503, or another pair, where classic places the request (`an_encoder_over_its_thresholds_beside_a_healthy_one_is_taken_by_classic_alone`). |
| (b) Lift the veto where no open encoder serves a usable pair. | A further pass over the pairs for each refused request, and an encoder answer that hangs on pairs instead of on encoders. |

**Decided: (a).**
The case needs two encode classes in one model with one overloaded.
The operator can end it with more encoders in that class or a higher load limit.
