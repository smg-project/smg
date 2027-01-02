# Grand Central: the design of the gateway as a host

Sections 9 and 11 of [the design](design.md), on a page of their own: sections 9 and 11 and their parts are below, and any other section number names a section that `design.md` holds or points to.

## 9. The gateway as a host **[partly]**

After stage 0 the gateway did not call the engine.
This section is the one change that brought it back, behind an option that is now on by default (section 9.3).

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

A realtime session's set-up was a third such place.
With no engine it still takes the least loaded worker that advertises the `realtime` label.
Under an engine it is a `single` request of its model, and no field of the document tells it apart.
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
  A worker replaced at its address keeps its entries there, at a told next life too: a removal alone takes them out.
  The trees take the document's numbers: its block size is a token tree's page, and a model's `index` entry states the size its trees are held to, how long an unused prefix stays (`ttl_s`) and how often a pass runs.
  The longest cadence, a `sweep_s` of 4294967295, starts no pass: the trees under it are held to no size and no lifetime.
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

  The gateway observes classic's match ratio series, `smg_cache_aware_match_ratio` ([the match ratio](metrics.md#the-match-ratio)), from a placement that states what share of the request its worker holds (`Placement::overlap`), in blocks, or inside a lent tree in the tree's tokens or UTF-8 bytes, as classic divides a tree's match.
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

  A single request's route answers by the engine's own answer.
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

  A pair's route answers by the engine's own answer.
  It is told to wait for a slot where the prefill side's filters leave its run nobody and a prefill with an open partner stands but for its admission limit.
  It is told so too where the pair's default takes a prefill at that limit, under a profile that lists it as a hard filter.
  The route's own test is asked before that word is said, as classic asks it.

  A pair the policy spec in force binds no pair plan for is refused with a 501 under the code `no_policy_plan_for_model`, with no retry hint.
  Its text says one sentence more: where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first.
  The start's warning names that family too.
  An encode request that the spec binds no encode plan for is refused the same way, and its text says that sentence of an `epd` binding.

  A model with no worker on a side, or with no pair that shares a transfer protocol, is answered for that ahead of the engine, as under classic.
  A pair the engine declined under any other name is answered as classic answers a policy that picked nobody.
  So is a pair shed under the worker its request names, whatever the reason.
  The answer stands under the engine's name, for the side the engine's refusal names.

  Every other refusal, but a decision the engine itself refused, is judged from the pools, as classic judges its own.
  A side with nobody open is the fleet's own state, and it is the role, the prefills first, whatever side the engine's refusal names.
  Where both sides stand open, the role is the side the engine's refusal names, and the decode's where it names none.

  One refusal is asked of the engine once more ahead of that verdict: a pair's own request that the engine shed for want of a worker.
  It is asked where each side holds a worker that the request may use and that is available now: ready, with its circuit not open, under its thresholds and under no liveness doubt.
  A veto can lift between the engine's read of a worker and the gateway's, and classic makes one pass more there.
  The second answer is the request's, and no pair is asked a third time.
  The first refusal's count is taken back ahead of the second ask (`InProcess::take_back`), so the engine counts the answer of the call, once.
  An encode request that carries an item is asked once, and so is a pair under its controller's answer: a pick, also one that the gateway gives up, or a refusal.
  A pair whose answer states why its controller gave none, as where the controller was away, answered behind the route's wait or left the request to its host, is asked once more, as the pairs of a gateway with no controller are.
  That second ask holds no answer of the controller's, so its pair tells the controller nothing of its end.
  A pick that the gateway gives up was charged by its controller: a second ask would state that request as the gateway's own, and its end would charge the gateway's limits of tokens.
  A pair that the placing call asks of no controller by its own rule is asked once too: its answer states no cause, and the gateway reads it as it reads a pick.
  A refusal that no veto caused is asked twice in that state too: a stage, a binding's labels or a hard demand that keeps nobody of a side.
  A pair that the second ask places books no part of its admission's load limits ahead of its send, as a pair asked again behind a prefill's wait books none.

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
  [The admission step](admission.md#the-smg-gateway) holds the hold's rules whole, for a gateway alone and [under a controller](admission.md#under-a-controller).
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
  A gateway beside its priority scheduler holds no request: its table does not say that it holds requests, and every check of a spec there refuses a written `scheduler`.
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

  The start refuses a written `scheduler` beside the priority scheduler, at `admissions.NAME.scheduler`: a request waits for its class in one hold alone.
  With no controller it also refuses the admission at which the caps of such admissions reach an explicit positive `max_concurrent_requests`, at its `scheduler.size`: a held request keeps its place in flight (default `-1` disables the outer bound while an active `scheduler` holds requests).
  Under a controller that cap is the fleet's, so the gateway refuses no spec by it.
  With an explicit positive `max_concurrent_requests`, it keeps fewer held requests than that bound instead: the next one that would wait is refused as at a full hold, and its ticket is given up.

  A standalone gateway keeps that same per-gateway limit on held and returning requests with an explicit positive `max_concurrent_requests`.
  Returning `first-fit` and `best-fit` turns that wait again past a full queue keep their permit across the turn, leaving at least one in-flight slot free.

  Beside a supplied spec the start refuses the prefill admission's three flags, so a pair waits for no prefill slot there.
  Under a controller with no supplied spec a pair that had its turn takes its prefill slot like any pair.
  Where the slot comes later than the turn's five seconds ([a ticket's life](admission.md#a-tickets-life)), the pair asks again as a new arrival, inside its first ticket's wait.
  With the prefill admission on, a pair that leaves that queue for a hold is counted there under `unavailable`.

  The fourth placement function is the encode stage's own selection **[built]**.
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

  Where the decode's side alone runs consistent hashing, the engine's first ask counts the decode's number itself, behind the prefill its profile picks (section 8.2).
  It counts among the decodes the route's rules take and its encode pass admits, as classic counts among the open partners its filter takes.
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
  The gateway composes that text from four fields of a worker's contract: the model's revision, the processor's contract, the embedding's dtype and its backend.
  A worker whose contract the classic rule takes on no side states none.
  The encode pass places one item among those encoders as classic's lines do, by the bounded walk.

  It spreads several items as they do, over the encoders that hold fewer than two requests and fewer than their limit.
  Each such encoder takes a contiguous chunk of items, placed by the chunk's first item (`EncodePlaced::runs`).
  Where fewer than two encoders are that light, one encoder takes the whole request.

  The request states a second rule of its route there: a decode of such a runtime is one that an encoder serves, by the classic rule's own test.

  With no shed option, encoders that are all over their overload thresholds take the items under both **[built]**.
  The encode pass lifts the veto where it left no encoder open (section 5.6, step 8).
  One fleet stays different from classic, by decision 21 (section 15): an encoder over its thresholds beside one under them.
  Classic may use the first where the second serves no pair it can place.
  The engine keeps the veto while an encoder is open.
  So classic places the request where the engine's reads the 503, or the two place it on two pairs.
  [Overloaded encoders](prefill-decode-and-encode.md#overloaded-encoders) says what an operator can do.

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
  The choice is made once, at the gateway's start: a document that a worker's `policy` label puts in force later on the running engine does not move it.
  Where a later document does either and the start's did neither, the engine reads what stands under that name, as its bytes.
  The explain route asks by UTF-8 text, so a decision kept under bytes that are no UTF-8 text is not found through it.
  A controller's pushed document is the exception: under a controller the write follows the document in force.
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
  Decision 16 settles that the engine's count stays, and that a request that is never sent is not counted.
  That decision was turned for a pair's decode, and for a single a controller places, whose dispatch it hears a round trip late.
  A single placed in the gateway's own process stays under it: its guard tells the dispatch with no round trip.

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

  The gateway's rank option (`dp_minimum_tokens_scheduler`) warns when every role is DP-aware, and refuses at the start for grouped roles (`*_dp_aware = false`) under either document.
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
| `--grand-central on\|off` | who decides, for the whole process; default `on` |
| `--policy-spec FILE` | run this document in place of the one the routing flags mean |
| `--print-policy-spec` | print the document the routing flags mean, as a gateway's own process runs it, and exit. A controller refuses some prefix rings of it, or keys them short (section 3.3) |
| `--check-policy-spec` | Checks `--policy-spec FILE` as startup would, lists each profile's stages on success, then exits. |

The first three came back with the change (decision 9), and the fourth came later.
No released version has them.

In a gateway whose every router is a third-party provider's, `on` changes nothing: no engine starts, the classic policies stay, and the start says so in one log line.
A document supplied beside such a mode is refused at the start, by the mode's name.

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

- The gateway's own rate limiter is no part of this design: the gateway keeps it.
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
  A first ask of a band that the document in force holds waits on a ticket of the gateway's own: the ticket keeps an ask that is still out, and a new frame leaves where none is.

- A controller that starts again holds no record of its run before.
  Its discovery registers its workers again, each ready at its registration's end (section 10.3).
  A gateway that followed the run before takes that list in place of the one it held once the list is proven (section 10.3), and not before.
  Until then the new leader holds the gateway's watch, its `WatchWorkers` stream, at its start, open and silent.
  From the first watch it holds so, it answers each ask `Busy` with no reason, and the gateway decides by itself over the list it kept, or holds the request, as where no answer comes in time.
  Ahead of that watch it answers so an ask for which its list holds no worker: that worker may still register.
  A watch that asks for a snapshot is not held.
  Nor is a watch of this run that fell behind the leader's log: it starts again at once, and the leader goes on deciding.
  A worker that a control call registered is gone until it is registered again.
  A synced standby that takes the lead holds the records and their statuses, and holds no watch.

- A controller that holds no document decides nothing: it has no source, or its start's document waits for its first lead.
  It answers each ask `Busy` with no reason, and the gateway decides the request by itself, under its own start's document.
  A request that holds a ticket asks again instead, and so does a first ask of a band that document holds, as above.
  A shed is a document's word, and such a controller sheds nothing.

- Open: where a gateway under a controller gets a worker's API key.
  The contract's worker entry has no field for one.

On main the controller's half is served: `Decide`, `Session` in part and `WatchWorkers` (section 10.1 says which part).
The gateway's half is built in part: the option, the worker list, the pushed document and the asks its routes make.
Under the option a gateway follows the controller's list into its own registry, and runs no discovery, no health checker and no load monitor.
The option needs `--grand-central on`, and is refused beside worker URLs, a discovery provider or a mesh.

The regular HTTP router asks the controller for a single request's worker: for a typed request, for one it streams through, for a multipart transcription and for a realtime session's set-up.
The gateway waits up to `--grand-central-answer-wait-ms` for the answer, 5 ms by default.
A controller ticket extends the wait if the ticket has more time left.
It takes the first of the answer's targets it can send to, and the request's dispatch and its end then go to the controller on `Session`, as the reports of the answer's lease.
Where no session stands, where no answer comes in time, or where none of the targets holds, the gateway's own engine decides the request over the followed list, under the document in force on that engine (the last one its controller pushed, else its start's).
A request that states its controller's ticket is an exception: with no answer it keeps the ticket, waits on it and asks again.
A first ask of a band that this document holds is another: it waits on a ticket of the gateway's own, which keeps an ask that is still out, and asks again where none is.
Decided so under a session that stands, the request tells the controller its end as above, and no dispatch.
With no session it tells nothing.
Every answer is placed by the route's own selection, handed the answer (`placement::OwnPlacer::select_single_of`), over the model's list as it stands behind the wait.
A transcription's route reads that list itself, and judges its refusal from the same read.

The gRPC routes ask for a single worker on the first attempt and on retries.
They state which media the worker must process, the input and output bounds, and which cache partition fields the wire must carry.
The gateway checks a pick against its current pool.
It reports a refusal with the same client code it uses when deciding alone.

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

On first attempts and retries, the gRPC pair stage asks for both workers together, with any runtime and transport pin.
Both workers must pass the required cache fields and hold the input.
Only the decode must hold the completion budget.
The gateway says whether both workers need vision or the prefill alone does.
A compatible decode can take the prefill's media identity in place of references.

The stage waits for the controller before prefill admission, within the remaining queue budget.
Admission checks the answer on its first pass.
If the pair has to wait for a slot, the gateway decides it locally, as on the HTTP pair route.

A gRPC pair's later decode is asked again too.
Behind the prefill's answer the gRPC route makes the call's two halves around the same wait, as the HTTP pair router does.
The call's frame states no runtime and no transport, though the pair's own ask states both for a pair held to one.
It repeats the cache requirements and asks for a window at least as wide as the first decode's.
The route's rule holds each decode the answer names to the request it built.

The call states the body's own id: the pair stage and the encode stage of a gateway that runs an engine keep that id for it.
The gateway's own engine is stated the same id where it decides a gRPC pair's or an encode request's decode again, as on the HTTP pair router.

For a request with items, the gRPC encode stage asks for the pair and each item's encoder in one call.
It waits before prefill admission, which checks the answer on its first pass.
The controller checks media on the encoders and the cache partition on the pair.
The gateway can use its worker list to explain a refusal without deciding again.
After a local decision finds no worker, the stage may ask the local engine again.

The gateway pins requests for LoRA adapters or selected-token scores to the runtime that serves them.
A request with items that names its worker states that number in its frame.
A controller's `target-worker` shed is the answer: the number is not counted again as classic counts it.
A retry selects just the pair, as a pair's retry does.
With no items, the stage asks for the pair alone, even when the request names a worker.
The gateway checks the pair against the route's rules.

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
So that hello's pages list it as dispatched on its worker, and a controller that offers protocol 3 holds it again from its welcome on ([a gateway's session](guarantees.md#a-gateways-session) names the protocols).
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

Two settings a gateway's routes read of a document follow each push that goes in force: a pair's `pairing` and the overload block's `shed_when_all_vetoed`.
They are written behind the engine's apply, the pairing first, so one request decided between can read the new document beside a setting of the one before.
Each is the pushed document's alone: a document with no pair plan, and a binding with no block, say the document's defaults, and the gateway's own options (`--pd-pairing-mode`, `--worker-overload-shed`) are read no more.
Until the first push the two are the start's.
A route derives a pair's classes under the pairing it reads at the request, and a membership keeps the classes of each mode apart.
A pair the controller answers is held to those classes too.

A start refuses a document whose bindings differ on an overload word, and one whose block is on while the gateway has no threshold.
A push holds neither refusal: such a document goes in force.
Where its bindings differ on the shed word the routes steer, and one warning line a push names the first binding that differs.
The engine still sheds by each binding's own word, so no request is refused against its binding: a binding that sheds loses the routes' re-check of the chosen worker alone.
Under a controller the gateway polls no load and builds a followed worker with no overload threshold.
Instead it copies the controller's published overload bit onto each followed worker object while the controller session stands, gated for default-judged workers by the pushed document's role-scoped `overload.enabled` switch (a worker whose registration states its own thresholds keeps its published verdict while defaults are off for its role).
When the session ends, the gateway lowers those copied flags so an outage never leaves stale vetoes stuck.
It restores them once the next session's watch sends an event, a snapshot, or a caught-up resume (`x-smg-watch-caught-up`; older controllers omit that header).
Routes under a controller skip the post-selection dispatch re-check against the raw copied bit because `Decide` and `WatchWorkers` ride separate streams and a binding's load limits can admit a worker whose published default bit is set; selection enforces each binding's overload verdict on both the controller and local fallback.

The controller publishes its own overload verdict for each worker in the worker's health bits, which snapshots and status events carry.
A missing bit gives no veto.
The controller publishes a veto at once and lifts it after two consecutive clear readings of that worker in one term and policy generation.
A poll counts only if at least one polled rank remains after the monitor merges newer pushes.
On relabel, policy change or takeover the leader withdraws a veto if it cannot dial the worker or no threshold remains.
A gateway stores the published bit in its worker table and propagates it onto each followed worker object while its session stands so local fallback honors steering and shedding.

A pushed document is not made from the gateway's own settings, and it is checked over the start's table.
If the gateway refuses a push, its engine keeps the document it ran.
The controller decides under the new one until it pushes a document the gateway takes.
The controller logs the refusal, and its spec read call, `GetPolicySpec`, lists it ([what each call does](service.md#what-each-call-does)).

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

The gateway states one name to its controller, made once at the start: under mutual TLS (`--grand-central-client-cert-path`), its verified client certificate subject; otherwise its host's name, a dash and its listen port, as `gateway-7c9f4-30000`.
Without mutual TLS, with no `HOSTNAME`, under port 0, or where the whole is no name a controller takes, it states a random one.
Two gateways that state one name end each other's session in turn, each with `ABORTED`, "a newer session of this gateway took this one's place".
That is one certificate subject shared by two replicas under mutual TLS, or one host name and one port on two machines or two overlapping processes of one host.
Each gateway's retry warning says so, with its name.
No dedicated flag names a gateway outside its client certificate ([Run as a service](run-as-a-service.md#3-point-a-gateway-at-the-controller) says how to keep one live gateway under a name).

The list is the controller's.
Under the option the gateway's admin routes refuse a worker write: `POST`, `PUT`, `PATCH` and `DELETE` on `/workers` answer 409 `WORKER_CONTROLLER_OWNED`.
It polls no worker's load, so `GET /loads` and its alias `GET /get_loads` answer 409 `LOADS_CONTROLLER_OWNED` in the same body.
Its `/readiness` is not ready before the follower has taken the controller's first list whole.
From then readiness is the registry's answer, also while the controller is away.
Under a pushed spec that follows the count of gateways it also waits for its controller's first count ([Under a controller](admission.md#under-a-controller)).
A gRPC worker of the list gets each advertised model's tokenizer as a mesh peer's worker does.
The task on the registry's events submits each load from the row's labels, the gateway's own paths, or that model's ID.
The gateway opens no cache-event stream to such a worker: a registration's steps open one, and the list does not.
Under `cache_aware` the engine then reads only the prefixes this gateway sent it.

The dial is plain by default.
Under a root file (`--grand-central-ca-cert-path`) it is TLS and never plain: the gateway trusts that root alone and holds the controller's certificate to the address's host.
Its start reads the file as the dial does, by the crate's own call (`PemFile::check_as_root`).
A file it cannot read, one with a block that does not decode, or one that holds no certificate refuses the start.

With `--grand-central-client-cert-path` and `--grand-central-client-key-path`, the gateway checks its certificate chain, key match and subject at startup (`ClientIdentity::check`) and dials over mutual TLS.
Its gateway name is the certificate subject (sole URI SAN, else sole non-wildcard DNS SAN, else sole CN), and the link requires a matching `METHOD_MTLS` welcome.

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
The controller's own registration probes for the version on every clear-text address, and the list tells it (`WorkerRow.http_version`).
The gateway probes none and dials as the record states.
A control call's record states no HTTP/2, since `WorkerSpec` carries no version, so it is dialed over HTTP/1.1.

The crate holds the gateway's call for a single request (`InProcess::place_asked`, then `Asked::place`).
It stands in two halves around the wait, because a `PlaceRequest` is not `Send`: the gateway states its request once for each half.
One call asks the controller once.
The gateway still checks the answer's targets against its local rules.
If none can take the request, the gateway releases the lease and decides locally.

An answer held past its lease's dispatch deadline is not placed either: the lease is released as abandoned, and the gateway's own engine decides.
A pair is asked at its prefill.
Where the gateway's document picks the decode behind the prefill and the request asks its decode again, the pair's frame states the later decode over a session of protocol 2 or later: the controller issues the prefill alone and books the decode at its send.
Any other pair is asked for both sides at once.
The decode call stands in two halves too (`Placement::decode_asked`, then `Placement::decode_placed`, the same on a pair's decode side, and the two calls of an answer that keeps that side: `Placed::decode_asked`, `Placed::decode_placed`).
Its frame goes over a session of protocol 2 or later alone, which the link holds as it queues the frame.
Where the frame left unanswered, or none of the answer's decodes can be sent to, the first decision's decode is sent and counted by nobody.
So it is where the answer is past its dispatch deadline at the second half: its side is released as abandoned.
What the gateway states beside a pair's lists crosses in no frame either, and is read of the answer's targets the same way: the places a side may take, the gateway's vetoes, its pair classes and its admission.
An encode request is its pair's one ask and states its items.
Each item's encoder is read against the gateway's own word of its encoders the same way.
Where that word or the classes of its prefills are of another length than their list, a request with items is not asked.
The gateway's own engine declines it, as with no controller.
An answer to one whose lists turned so across the wait is given up, whatever it says.
An encode request's frame states the number its request names its worker by, as a pair's frame does.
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
