# Worker rows and jobs

The controller keeps one row a worker.
This page covers a row's bounds, the door a host writes rows through, what a host reads back and the controller's probes.
It also covers the worker jobs of a host that keeps the store in its own process.

[Run the service](service.md#worker-discovery) covers worker discovery, and [Embed the engine](embedding.md#worker-objects) the worker objects a host keeps beside its rows.

## A worker's row

A registration states the row's facts.
One that states a fact past its bound below is refused, and a refusal for a bound names the fact.

| Fact | Bound |
|---|---|
| The URL | 2,048 bytes |
| The runtime, the zone, a model id | 256 bytes each |
| The labels | 128 of them, a key of 128 bytes, a value of 4,096 |
| The row as a whole | 16,384 bytes |

- A URL, a runtime and a model id hold no blank and no control character.
  A model id is not empty.

- No count bounds a row's model ids, and no bound of its own holds an encode offer's connector or its contract: the row's size does.

- An encode offer's connector and its contract are held to no rule of their words.
  A control call's is read past the blanks around it, and a blank one states none.

- A control call's row is weighed as the wire frames it.

- A row that a job's step writes at the controller's door is weighed by the store's own measure (`WorkerFacts::weight`).
  Its numbers weigh 166 bytes, and each text it counts weighs its bytes and 5 more.

- Such a row weighs 22 bytes more where its worker states a fact for a request's hard demands, and 3 more where it takes images.
  It weighs 11 more where its encode offer states anything.
  A priority other than zero weighs 7 more, and a drain window 7.

- A row that states the HTTP version its worker answered weighs 3 bytes more.

- Three texts are weighed twice: the URL, the runtime under a scrape interval, and the value of a `policy` label.
  The engine's address is a text of its own beside the URL.

- A provider's row also weighs its maker's name and key.

- That measure is never under the wire's weight, so a row within the bound fits a frame.

## The membership door

A host's registration and removal steps write rows at a membership door, `worker_host::MembershipWriter`.

- The door lays a found worker's facts over the row at its URL, marks a row draining and takes a row away.

- Only a row's maker lays facts over it.

- Facts that name another URL than the call's are refused.

- A removal names the row its asker saw, by id and revision.
  [Removal](#removal) says who may remove whose rows.

- The crate holds one door, the controller's own, for a replica that may lead.
  It holds none over a store alone.

- `worker_host::facts` reads a worker object back to a row's facts.

- It reads whether the worker takes images of the object's `supports_vision` label: none where the label says `false`, images under any other value and under no such label.

- A registration by the `RegisterWorker` call states that bit itself (`WorkerSpec.vision`).
  A new row whose registration states none is read as a found worker is, by the registration's own `supports_vision` label.
  A registration that states none over a standing row keeps the row's bit, whatever its labels say.

- A decision reads that bit of a decode on one runtime alone: the runtime whose encoders push their output.
  The worker crate's rule names it (`RuntimeType::decode_held_to_vision`), and a gateway's own selection calls the same method.
  A decode of a runtime name that crate does not read keeps its bit.

- A decode of any other runtime that the worker crate names is lent as one that takes images, whatever its bit says.
  Its row keeps the bit, and a registration's answer and a watch tell it.

- A patch of a row's labels moves no word of it.
  The row keeps its bit under a label that says another, until the worker's next registration states the label's word.

- It reads whether the worker processes media by reference, and whether by the gateway's own pipeline, by the worker crate's rule for a worker (`smg_worker::labels::accepts_media_refs` and `runs_gateway_pipeline`).
  The standing row has no word in either.

- That rule reads the worker's runtime, its wire and its `mm_processor` label.
  A gateway's own selection reads a worker by the same rule: its file calls the worker crate's two functions.

- A registration by the `RegisterWorker` call states those two itself, among its demand facts (`WorkerSpec.demand_facts`).
  A block it states is the row's, whole, and one it leaves out keeps the row's.

- A patch of a row's labels moves neither word.
  The row keeps both under a label that says others, until the worker's next registration.

- It reads an encoder's and a prefill's end of the encode handoff of the worker's own parts.
  The standing row has no word in it, and a worker of another role keeps the standing row's end.

- The runtime states the form, by the worker crate's table (`smg_worker::pd::encode::encode_handoff`).
  Three labels state a role on a connector, by that crate's rule (`ec_role`): `supports_ec_transfer`, `ec_role` and `ec_connector`.

- Under a prepared input the worker's capability states its contract (`prepared_contract`).
  The end takes an item's references where the worker processes them and its form is a push or a prepared input.

- A registration by the `RegisterWorker` call states its end itself (`WorkerSpec.encode`).
  A block it states is the row's, whole, and an empty one states no end.

- A new row whose registration states no block is read as a found encoder or prefill is, by the registration's own runtime and labels.
  A registration that states none over a standing row keeps the row's end, whatever its runtime and labels say.

- Such a new row states no contract: a registration carries no prepared-input capability.
  So under a prepared input it has no end until a registration states the block.

- A patch of a row's labels moves no part of the end.
  The row keeps it under labels that say another: a found worker's until its next registration, and a row of the call until a registration states a block.

- The steps of [Running worker jobs over a local store](#running-worker-jobs-over-a-local-store) call the door.
  A controller built with the `discovery` feature runs them for the workers its discovery finds.

**What a worker object holds narrower.**

- `worker_host::object` builds a row's object.
  It holds a part of a second as a whole one, a threshold of zero as one, and a runtime's name as the worker crate reads it.
  The row keeps its own word of every fact that object holds narrower.

- The pair rule and the encode classes read a row's runtime name as that object does.
  So do the controller's count of members outside the `runtimes` list and its registration's check of a scrape family.

- A name that is not empty and that the worker crate does not know is the exception.
  The object holds no runtime for it, and the four readers compare it as written.

**What the controller's door also refuses.**

- A fact that its log does not carry to a standby.
  Those are a pairing descriptor, an empty zone, an encode offer's empty connector or contract, and a zero where the row means none.

- A worker of the host-local ZMQ wire whose row names no gateway, as it refuses a control call's registration of that wire.

- One gateway holds that socket, and such a row would stand in every gateway's pool.

**What a host reads back.**

- A host that keeps worker objects reads a row off their holder, `worker_host::Objects`: each call builds the row again, a copy of its facts.

- `Objects::read_row` reads a row by its id, and `Objects::read_row_under` by its exact registration key.

- `Objects::checkpoint` cuts the rows that the holder and the store both hold, in one turn of the holder.
  It states the log's place, or the default place for a store that keeps no log.
  It takes the store that the holder's write calls tell.

- Each read takes the holder's turn, so a writer of a row waits for it and no decision does.

- Code that runs inside that turn calls none of these reads: the read never returns there.
  The store calls its journal inside the turn of a holder's write of a row, `Journal::released` too, and of its cut (`Journal::head`).

- A row read so carries the models its worker object serves now.
  A row read alone carries the status that object states, and a row of the cut carries the status the store holds.

- The cut reads the place with the store's word in one hold of the store's lock: the rows that stand, their statuses and the epoch.

- Models that a host sets on worker objects through the registry are read row by row.
  A cut may hold one object's new list beside another's old one, and a list the log holds no word of yet.

## Probes

The controller probes its workers while it leads.

- Its binary is built with the `controller` feature, which holds the prober.
  A build without that feature holds no prober.

- A row's health policy sets the probe interval, timeout and two thresholds; a zero means the default: every 60 s, 5 s timeout, 3 failures, 2 passes.

- The controller counts the interval and the timeout in whole seconds, one at least.
  It counts each threshold as one at least too.

- Where a pending row is probed, its first probe is due at once.
  A probe that starts sets the row's next one due an interval later.
  At most 128 probes run at once, one a row.

- A row keeps its probe times across a change of leader.
  A new leader probes each row that carries a verdict at the row's next point.
  The points are the instants a whole number of intervals behind the row's admission, and every replica holds both.

- A row whose point fell while no replica probed is probed at once at the take.
  The new leader reads that off the last frame it heard of its leader, or off the end of its own last term.

- Under the default lease of 3 s and the default interval of 60 s, that is about one row in twenty.

- A replica that heard no leader and led no term probes each such row one interval behind its take.

- Three things move a leader's probes off those instants.
  The first is drift: each probe is armed from the pass that launched the last, so a term's probes run later for as long as it lasts.

- The other two are probes at once, which count from their own instant: a row laid again or made up at a take, and a probe brought forward.

- So a row whose leader left between its point and its late probe is taken as served.
  It waits for its next point, and close to two intervals pass between its probes.

- A new leader counts a row's failed probes from nothing.
  So a row some failed probes into its threshold is given the whole threshold again: two probes more at most under the default policy.

- A new leader reads again the KV transfer engine id of each KV worker: a prefill or a decode worker on gRPC that names a KV connector.
  A standby reads no engine, so an id the old leader still had to read would stay unread.

- A ready worker's next passed probe makes that read, and its row is written again where the id moved.
  A read that fails is made again at the next passed probe.

- A row that is taken out or failed and passes a probe short of its threshold has its next probe brought forward, to one timeout later where that is sooner.

- A ready row vetoed unreachable by liveness is probed at once, or one timeout behind the last such probe where that is later.
  While the veto stands, each probe that leaves the row ready brings the next to one timeout behind its launch where that is sooner.

- A probe that moves a row's status starts both counts in a row again, of passes and of failures.

| Probes | What follows |
|---|---|
| One passed, for a pending row | The row is ready. |
| `success_threshold` passed in a row | A taken-out or failed row comes back ready. |
| `failure_threshold` failed in a row | A ready row is taken out. |
| Three times as many more failed in a row | That row fails. |
| Ten times `failure_threshold`, for a pending row that never became ready | The row fails. |

- A row that this replica's discovery made and that comes back into service is registered again at its source's next pass.
  Its engine may be another process at the same address: the row's context window, image bit and labels follow what the engine reports then.

- That registration is an `Upsert` job.
  The same worker is changed in place and keeps its id, its status and its running requests.
  One with another role, wire or models is the URL's next life.
  Where the engine reports what the row states, nothing is written.

- At an address with no scheme, a worker that now answers on another wire is registered under that wire's scheme.
  The same write removes its rows under the old scheme.

- That registration reads its engine twice, the second time strictly.
  Where a call of the strict read fails or the two reads differ, no row is written.
  The row stands as it was, and the worker's next return into service asks again.

- Where a timeout cancels that registration before it writes, the source's next pass asks again while that same instance still stands.

- Where the source publishes another instance at the address, the pass leaves the return refresh unspent and submits the standing row's removal alongside the new registration.
  A return registration that meets another discovered instance at the address is refused before its dial.

- A row registered over the membership door is not read again: its maker states its facts.
  A leader that changes before that pass reads nothing, and the worker's next return into service asks again.

- A replica that does not lead moves no row by a probe: its rows keep the status its leader's log tells.

- A row whose policy turns probes off is not probed.
  A registration that writes such a row sends it a connect signal, which leaves it ready.

- The signal can be lost, as where the call's term ends first or a drain comes ahead of it.
  An upsert of equal facts sends it again to a row that still waits for it.

- The controller's own registration of a worker it found sends the signal too, whatever the row's policy.
  Its job dialed the worker and read its models, so the row is ready at the registration's end, and the probes judge it from there.

- A registration of a found worker whose read of the engine came back with nothing reads it again, strictly.
  Where a call of that read fails, or it reads what the first read did not, nothing is written.

- A new worker then gets no row, and a standing row stays as it was.
  The source's next pass asks the registration again.

- An engine that has no such call has nothing to confirm: its worker is registered as it was read.
  A read that got some of the engine's facts is not read again: a call of it that failed leaves a gap, as before.

- That signal goes to a row the registration's write registered, and to a URL's next life.
  A row it left unmoved or changed in place keeps its status.
  A worker on the host-local wire waits for its handshake.

- A found row whose signal was lost is pending until a probe passes.
  So is a row that a `RegisterWorker` call registered with its checks on: nobody dialed that worker.

- A row that one gateway alone reaches is not probed either, whatever its policy says.

- A probe removes no row.

## Running worker jobs over a local store

A host that keeps the membership store in its own process can use `registration_into_store` and `removal_from_store`, with the `worker-host` feature.

- The steps write rows through the membership door, which the host hands them.

- The door must write through the holder's write calls, `Objects::upsert`, `Objects::patch` and `Objects::remove` among them.
  The object holder writes the registry with each row.

- The host supplies the job queue and runs the workflows.

### Registration

`write_workers_at_door` waits for creation or the host's last checks.
It takes the three job modes.
The table and the points below say what this step's write does.
A job's earlier steps have refusals of their own.

| Mode | What it does |
|---|---|
| `Upsert` | Registers an absent URL. A standing row under a stated URL is left, changed in place or replaced, as its facts say. Others of the engine leave: see below. |
| `CreateOnly` | Adds rows under free URLs. A row under a stated URL, or any other row of the engine, fails it, whoever made it. One exception stands below. |
| `ReplaceById` | Is laid over the row behind the registry's worker of that id, at the revision the job names. |

- The step lays a job's workers, the ranks of one engine, in one turn of the door.
  For an `Upsert` or a `CreateOnly` job the door checks each row and the group ahead of the first write, and a refusal there writes nothing.

- A door whose lead can move asks its term ahead of each row's write.
  A refusal at a row's write, a lead found lost or a row moved by another writer, leaves the rows written before it standing.

- These rules are of the rows the door's object holder has laid, and a row is an engine's where its own facts name that engine.
  [Embed the engine](embedding.md#worker-objects) says which rows stand apart from the holder.

- A `CreateOnly` job that a standing row fails answers "already exists", unless a row's own check fails first.
  That row may stand under a URL the job does not state: an add takes no row of its engine away.

- The exception is the write step's own.
  Standing rows do not refuse its write where each row under a stated URL is the add's maker's, states equal facts and does not drain.
  The engine must have no other row, and a row must be left to write.

- So a later attempt of the step, under a term that holds, can lay the ranks left unwritten.

- A found worker's context window is among those facts.
  A standing rank fails the later attempt where its worker's cards state a window and its row states another, or none.
  An `Upsert` job whose rows fit their bound lays the ranks then, and the standing rank is changed in place.

- So is whether a found worker takes images.
  A standing rank fails the later attempt where its row's word is not its label's, and an `Upsert` job lays the ranks then.

- So are a found worker's two words on media by reference.
  A standing rank fails the later attempt where its row's words are not the worker's own, and an `Upsert` job lays the ranks then.

- So is a found encoder's or prefill's end of the encode handoff.
  A standing rank fails the later attempt where its row's end is not the worker's own, and an `Upsert` job lays the ranks then.

- An `Upsert` write takes away the engine's standing rows that the job's workers do not state.
  Another maker's row among them refuses the write, and nothing is written.

- A `ReplaceById` job takes one built worker.
  A job that builds several is refused before any is written, as the gateway's own replacement is.

- A `ReplaceById` job fails where that worker left or moved.
  It also fails while that worker drains: a removal wins over a replacement that lands inside its drain window.

- A replacement that changes labels, checks or thresholds is made in place, and the worker keeps its id.

- So is one that moves the context window the row states: the widest a gRPC worker's cards state.
  The widest can move by a card's own change, or by a label that a card reads its window from.

- So is one whose `supports_vision` label moves whether the worker takes images: to `false`, or away from it.

- So is one whose `mm_processor` label moves whether the worker processes media by reference, or by which pipeline.

- One that changes the role, the wire or the models is the URL's next life, and the worker takes a new id.

- The next life's object takes the old one's place in the registry, with the requests still running on the worker and its circuit breaker.
  A breaker that is open goes on trial when the next life turns ready.

- That next life starts pending and is admitted anew: the probes counted for the worker before it are not its own.

- `registration_into_store` takes the object holder for that read.

- It is a step of the local kind: it skips a registration of another kind, whose workers the host's own steps write.

**Who writes as whom.**

- API and startup jobs write as control calls.

- A discovery job writes as provider `discovery`, using the spec's address as its key.

- For example, a job for `http://worker:8000` uses that one key even if the job builds two ranks at different registered URLs.

- Health jobs cannot register workers.

### Removal

A removal selects workers and marks their rows with `drain_workers_at_door`.
It waits for them to settle, then takes their rows with `remove_workers_at_door`.

- The settle waits the drain window the worker was registered with, one day at most.
  A longer window ends the removal at the day, with the worker still draining.

- One job waits the longest window among the workers it drains.

- The worker's row carries a window that a registration states, cut at 4,294,967,295 seconds, and the object built from the row takes it.

- A found worker's row carries one where it is not the default.
  At the default it keeps the number where its standing row states it, and a replacement by id states none.

- Each write checks the row id and revision, and each removal write has one attempt.

- A worker that an `Upsert` job finds again while its removal settles is registered anew.
  Its row takes the URL's next life, out of the drain, and the pending removal leaves it.

**Who may remove whose rows.**

| Asker | The rows it can remove |
|---|---|
| API and startup jobs | Control rows. |
| Discovery | Rows of provider `discovery`, under any key. |
| Health | Rows within its scope, by the row's maker. |

- Health has three scopes.
  `Disabled` permits no rows, `DiscoveryOwned` permits provider rows, and `AllLocal` also permits control rows.

- The controller's door includes the asker in its removal audit lines.

- Where the door refuses a removal for its asker and the job drained nothing, the removal fails at the drain.
  It answers the door's sentence as a rule.
  Such a row is another maker's, or outside the health scope.

- A host step behind the removal reads in the job's selection the workers the removal took or found gone, and an object no row stands for.

- A step that succeeds drops from that selection a worker it read as left standing.
  Such a worker moved, stands under an id the removal does not name, or was refused by the door.

### Load and health

- The leader's load monitor takes the load records on a worker's stream, and a standby's drops them, as each monitor reads its replica's lead.
  A record at a change of lead can go either way.

- The `worker-host` feature has no load sink over the store, only the health checker's.

- `worker_host::HealthAdapter` hands probe outcomes to the worker objects, and tells the store's rows the status each object takes.

- The controller's own service runs the health checker over `HealthAdapter` while it leads.
