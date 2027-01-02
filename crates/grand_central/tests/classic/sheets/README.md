# The recorded policy sheets

What the gateway's own routing policy code picks, recorded row by row. The gateway chooses a worker for each request
with a load-balancing policy, and this crate builds those policies a second time. The test target
`tests/classic_rows.rs` replays every row of each sheet that has a module there through the new code, and fails on a
row it decides differently. A sheet with no module yet is read and owed by name. The
reference is the gateway's policy code at the commit a sheet names, run, never read.

One sheet records no pick: `pair_index.json` holds which prefill and decode workers the gateway pairs, the lists a
pair's placement then picks from.

One sheet records one rule under every policy: `all_vetoed.json` holds what the gateway answers when every usable
worker of a pool is over its overload thresholds or doubted by the liveness tracker, and what a routing key gets
under consistent hashing while its own worker is over them or doubted. It also holds the gateway's answer over open
circuit breakers: a pool behind them on every worker, and one worker a soft veto stands on among them.

One sheet records a request that carries encode items: `encode_pair.json` holds the pair the gateway picks for it,
the encoders it offers the request's items and the encoder each item takes, or the name of its refusal.

One sheet records the placement of a pair: `pair_select.json` holds which prefill and which decode the gateway
places a request on, over two pools its pair index has paired.

One sheet records that placement behind the prefill admission alone: `pair_bound.json` holds what the gateway
answers where a prefill that holds the admission's bound has an open partner, and where it has none.

One sheet records that placement on the wire that carries one runtime's request: `pair_runtime.json` holds which
pair the gateway places where the workers of one known runtime stand beside workers of another or of none.

One sheet records that placement for a request that names its worker: `pair_named.json` holds which pair the gateway
places where a request states a number under `x-smg-target-worker`, on each side whose policy reads it.

One sheet records no pick and no policy: `overload.json` holds whether the gateway reads one worker as overloaded
after each thing its load monitor is handed about the worker.

One sheet records one rule over the policies that read no routing key themselves: `sticky_override.json` holds
where the gateway's routing-key override places a keyed request, and what it does with a key that has two
requests in flight on its worker. It holds where a request with no key goes beside a pinned key too: the
policy's own pick, as with the override off.

One sheet records that override on the two sides of a pair: `pair_sticky.json` holds which pair the gateway places
a keyed request on, request after request, each side under its own pin.

One sheet records that override on one key in a gateway of many routers: `sticky_families.json` holds where the
gateway places a key's single request, its token count and its pair, request after request: a pin a role, and a
token count under the single request's.

Two sheets record a rank of one worker and no worker: `minimum_tokens.json` holds the rank the gateway's
minimum-tokens policy gives each request after each thing its rank cache is handed about the worker, and
`sticky_rank.json` holds the rank the gateway pins each request of one grouped worker to by its sticky key.

One sheet records round robin's turns under a request's own rule: `ruled_turns.json` holds where the gateway
places one round of requests again and again, the requests that state a rule beside those that state none.

One sheet records those turns for a pair: `ruled_pair_turns.json` holds where the gateway's pair placement puts
one round of pairs again and again, the pairs that state a rule beside those that state none.

Four sheets record no policy: each holds one of the gateway's hard demands, what a request must have of the worker
that takes it, kept before any policy runs. `retry_wire.json` holds the runtime and the transport a retry stays on,
`media_refs.json` where a request's forwarded media references and its pixel media may go, `context_window.json`
the two bounds a worker's context window puts on a request, and `constraint_decider.json` the workers a retry may
take once the request's constraint was decided on its first worker. Each also holds the gateway's refusal where a
demand leaves the pool nobody.

```
crates/grand_central/tests/classic/sheets/
  power_of_two.json        one sheet per policy: its recorded rows
  manual.json
  prefix_hash.json
  pair_index.json
  all_vetoed.json
  encode_pair.json
  pair_select.json
  pair_bound.json
  pair_runtime.json
  pair_named.json
  pair_sticky.json
  sticky_families.json
  overload.json
  bucket.json
  minimum_tokens.json
  sticky_rank.json
  cache_aware.json
  sticky_override.json
  ruled_turns.json
  ruled_pair_turns.json
  retry_wire.json          one sheet per hard demand of a request
  context_window.json
  constraint_decider.json
crates/grand_central/tests/unit/worker_host/found/
  media_refs.json          media-reference demand sheet (shared with unit tests)
model_gateway/src/         the gateway's recorders, each a test module beside the code it runs
  policies/classic_rows.rs                                                  power_of_two.json
  policies/classic_rows/classic_least_load_rows.rs                          least_load.json
  policies/classic_manual_rows.rs                                           manual.json
  policies/classic_prefix_hash_rows.rs                                      prefix_hash.json
  policies/classic_all_vetoed_rows.rs                                       all_vetoed.json
  routers/common/pair_index/classic_pair_rows.rs                            pair_index.json
  routers/grpc/common/stages/worker_selection/classic_encode_pair_rows.rs   encode_pair.json
  routers/common/classic_pair_select_rows.rs                                pair_select.json
  routers/common/classic_pair_select_rows/classic_pair_bound_rows.rs        pair_bound.json
  routers/common/classic_pair_select_rows/classic_pair_runtime_rows.rs      pair_runtime.json
  routers/common/classic_pair_select_rows/classic_pair_named_rows.rs        pair_named.json
  routers/common/classic_pair_select_rows/classic_pair_sticky_rows.rs       pair_sticky.json
  routers/common/classic_pair_select_rows/classic_sticky_families_rows.rs   sticky_families.json
  routers/common/classic_pair_select_rows/classic_ruled_turn_rows.rs        ruled_turns.json
  routers/common/classic_pair_select_rows/classic_ruled_pair_turn_rows.rs   ruled_pair_turns.json
  policies/bucket/classic_bucket_rows.rs                                    bucket.json
  routers/grpc/common/stages/request_execution/classic_sticky_rank_rows.rs  sticky_rank.json
  routers/grpc/common/stages/worker_selection/classic_hard_demand_rows.rs   retry_wire.json
  routers/grpc/common/stages/worker_selection/classic_hard_demand_rows.rs   media_refs.json
  routers/grpc/common/stages/worker_selection/classic_hard_demand_rows.rs   context_window.json
  routers/grpc/common/stages/worker_selection/classic_hard_demand_rows.rs   constraint_decider.json
  policies/classic_cache_aware_rows.rs                                      cache_aware.json
  policies/classic_sticky_override_rows.rs                                  sticky_override.json
crates/worker/src/         the worker crate's recorders, test modules beside the load monitor
  load/monitor/classic_overload_rows.rs                                     overload.json
  load/monitor/classic_minimum_tokens_rows.rs                               minimum_tokens.json
```

One recorder is kept with the gateway's unit tests: `classic_ruled_pair_turn_rows.rs` stands at the same path
under `model_gateway/tests/unit/`, and its parent mounts it from there.

## A sheet

A sheet is one JSON object: `recorded_from` (the commit of main its recorder ran on), `policy`, and `rows`. A
change that gives a recorder new rows runs that recorder on the main under it: the sheet names that main, where
the recorder does not hold the new rows yet. A row is a
pool of workers, what a router knows of each one (the requests it holds on it, and the worker's load report or its
routing keys), one request shape and what the policy picked for it. There are two kinds of row:

- **sequence row:** a list of steps (a pick, or new facts about every worker) and the worker each pick chose, in
  order. The recorder runs the row twenty times, each time from a fresh policy, and stops if the runs disagree, so a
  sequence row is the same in every recording of one commit.
- **drawn row:** the policy draws, so the row records how often each worker was chosen over 6,000 single decisions,
  each from a fresh policy. The draws are the gateway's own and cannot be seeded, so a drawn row is one sample: a
  second recording of the same commit gives other counts within the same spread. Compare shares, never counts.
  The replay takes two rows as one distribution when a worker never picked on one side is never picked on the
  other and every other share lies within four standard deviations of the difference of two samples of that size.

The rows of `all_vetoed.json` are sequence rows and drawn rows of one shape. A row names the policy its pool runs
under and whether shedding is on. Each worker has the requests the router holds on it and a state: `free` (ready,
under its thresholds), `over` (ready, over them), `stalled` (ready, doubted by the liveness tracker),
`stalled_over` (ready, doubted and over them), `breaker` (ready, under its thresholds, behind an open circuit
breaker) or `down` (not ready). A step is a pick (with the routing key the request carries, if any, and the workers
an earlier attempt tried), new loads for every worker, or new states. A pick is recorded as the worker's place in
the row's list. A request placed nowhere is a number past the last worker: the count of the workers when the gateway
sheds it as an overload shed, the count plus one when it finds no worker to use.

A ring row carries `ring_key`: its request is placed by that routing key on the hash ring. Two rings put one key on
different workers, so a ring row lists its workers in the key's ring order: the worker the key lands on first, then
the one it passes to when that worker is down, and so on. The recorder finds that order on the gateway's ring by
placing the key with every worker free and then with the members found so far down, and a reader finds it the same
way on its own ring. A ring row's loads, states, tried lists and answers all count in that order, so an answer of 0
is the key's own worker and 1 the next member of the ring, on whatever ring replays the row. A row under consistent
hashing with no `ring_key` records what a request without a routing key gets.

The rows of `bucket.json` are sequence rows and one drawn row. A row names the policy's configuration in the
gateway's own spelling: the two parts of its balance rule and the interval of its adjustment in seconds. Its pool is
prefill workers the policy lists (`prefill`), or regular workers nobody listed (`regular`), which the policy draws
from. A step is a pick, which workers are ready from here on (`ready`), a prefill worker that registers (`join`: it
takes the next number, and the policy is handed every listed worker again, as the registration does) or a worker
that leaves (`leave`). Two steps more are a worker's update. One takes the row's model from the worker (`unserve`):
it stays registered, the policy is handed nothing, and its callers offer it no longer. The other gives the model
back (`serve`): its callers offer it again, behind the model's other workers, and the registry's list of prefill
workers, which a later `join` hands the policy, keeps the worker's place.
A request carries the row's clock at its placement in milliseconds (`at_ms`) and its size as
the policy reads it: the count of its token ids (`tokens`), else the characters of its text (`text`), else zero,
with the workers an earlier attempt `tried`. An answer is the worker's number: its place in the row's first listing,
or the number it joined under. The policy reads two clocks, and the recorder stands for both. The window dates each
booking by the system clock, so before a step the recorder moves every queued booking back by the time the row's
clock advanced. The adjustment runs on a thread once an interval, and the recorder runs the same adjustment at every
whole interval of the row's clock, counted from the row's first request, before the request that reaches or passes
it. No row places a request where a booking's age stands within a second under the window's length, so the system
clock's own microseconds between two steps decide nothing.

The rows of `cache_aware.json` are sequence rows and six drawn rows. A row names the matcher its requests reach
(`matcher`): the tree of text (`text`), the tree of token ids (`tokens`) or the index of the blocks the workers
report (`events`). It names the policy's configuration in the gateway's own spelling (`config`): the match
threshold, the two parts of the count gate, the block size, the two KV gates and, where a row sets one, the
selection temperature, the overlap decay, the accounting time and the uncached credit. Each worker has the
requests the
router holds on it, a state (`free`, `over` or `down`, as on the all-vetoed sheet) and its load report where it has
one, as on the power-of-two sheet. A step is a pick (its `prompt`, and the workers an earlier attempt `tried`), the
end of an earlier pick's request (`complete`, by the pick's number among the row's picks), new loads, new states,
new reports, or, under the index, the blocks a worker stored (`stored`) or removed (`removed`: the blocks of a
prompt past its first `kept_blocks`). A row under an accounting time can also wait (`wait`, in milliseconds).
A prompt is written as runs of token ids, as on the prefix hash sheet; under
the text matcher it is carried as text, each id as four hex digits. Every prompt and every shared prefix is whole
blocks: sixteen token ids, or sixteen characters of a text. A picked worker holds one more request. A tree is
written at every pick: the picked worker holds the prompt from then on. The index is written by the `stored` and
`removed` steps alone, and a row under it stores a block before its first pick, since over an empty index the
policy reads its tree of token ids. The replay hands the engine what each worker holds as a host lends it: under
the index the affinity column, every worker's own depth, and under a tree the rows of the tree's match, the
deepest holders alone, since the gateway's tree names nobody else. Beside those rows it hands the match's two
numbers, its size and the prompt's in the tree's own unit, which it derives from the row's prompts: token ids by
whole blocks, and a text's characters one by one. A row under the index is replayed by the replay's own count of
the blocks each worker stored. A row under an accounting time is replayed by the engine over a gateway's worker
objects and the index of cache events its host lends: the engine writes its own record of sent prefixes as each
dispatch is said. The policy dates a booking by the system clock, so the recorder sleeps through a `wait`, and
the replay moves its own clock by it. A row's time is a minute, or twenty milliseconds under a wait of sixty.
A row under the uncached credit runs over those worker objects too: the host that holds a request's decision
says at the dispatch what the request's worker holds of the prompt.
The replay builds a row's profile from the crate's `cache_aware` preset.
It sets on the preset each number of the row's configuration that differs from the gateway's command line
default, and a tree row names its source. So a row recorded under those defaults asks the preset as it is named.
A row's selection temperature, its overlap decay, its accounting time and its uncached credit are set on the
preset's `prefix-affinity` stage, where the gateway's settings write them.
The sheet records none of these yet: the hash index, a cache namespace, a pool over 32 workers, the trees'
eviction, a prompt that ends inside a block, a worker that leaves, and the warm-up slice with its diversion (every
worker of a row is as young as the row, and no index holds a thousand blocks).

The rows of `encode_pair.json` are sequence rows of their own shape. A row is a fleet: its encoders, its prefill
workers and its decode workers, each named by its place in its list, with what the gateway reads of it from its
registration and the requests the router holds on it (`in_flight`). An encoder has its `runtime`, the `handoff` its
runtime hands an encoded item to a prefill worker in (one of three forms, or none), whether it states the
producer role of a `connector` (`ec_producer`), whether it takes `images`, whether it processes `references` itself
and whether it is ready (`open`). A prefill worker has its consumer role and connector and its `partners`, the
decode workers the gateway pairs it with. A decode worker has whether its registration says it takes images; the
gateway holds the decode workers of one runtime to that and no other's. A row names the policy each side of its
pair is picked by and the policy an item's encoder is picked by. No row draws: under `power_of_two:least_requests`
a row leaves the policy at most two workers, which hold different numbers of requests, and it takes the one that
holds fewer. A request has the key of each of its encode items and what it asks: whether the items are references,
whether they carry images, whether the decode side must take images, and whether each item is encoded on its own
(`fanout`). The answer to a request is `placed` (the prefill and the decode worker, the encoders the items were
`offered`, the `keys` the items were placed by and the encoder each key took) or `refused` (the refusal's `name`; a
refused placement of the pair adds the `role` it names and `why`). Without `fanout` a pushing runtime places a
request's items as one key, a hash of them, so such an answer has one key however many items the request has. Under
`consistent_hashing` a key's encoder is the owner the gateway's ring gives it among the encoders offered; another
ring gives the same key another of them.

Three rows of `encode_pair.json` run under the sticky routing-key override. Such a row states the sticky map's
`assignment`, and a request of it the routing key its header carries (`key`). A request may state the requests the
router holds on each prefill and on each decode from that request on (`loads`): a row turns the loads between two
requests of a key, so a kept pair is told from a pair picked again. The sticky map places each side of the pair
under the key and no encoder: an item is placed by its own key, whatever key its request carries.

A `handoff` is `push`, `rendezvous` or `prepared_input`. A row states what this crate's encode rule reads of each.
Under the third, an encoder and a prefill worker have their `contract`: the one text the gateway states for the
worker, which the rule compares whole. Such an encoder has the `limit` of running requests its registration
states, where it states one.

Under `consistent_hashing` the gateway places one item of a `prepared_input` pair by the ring's walk under a load
bound, so the walk's first encoder is not always the key's. An answer placed on such a pair has each key's place
on the gateway's ring (`places`) and the offered encoders in the order the walk reaches them from there (`walks`).
The replay lends that ring, and holds each key to its recorded encoder.

Several items of a `prepared_input` pair are a spread. The gateway hands its encode policy the light encoders: the
ones that hold fewer than two requests and fewer than their limit. It asks once a chunk of items, each time less
the encoders the earlier chunks took. With one light encoder, or none, one encoder takes the whole request by its
first item.

A spread's row records its chunks. Its `offered` is the first chunk's list, and its `keys` are the chunks', each a
chunk's first item. Its `walks` are each chunk's own list in the ring's order.

The rows of `pair_select.json` are sequence rows and drawn rows whose pick is a pair. A row names the policy each
pool runs under (`power_of_two` carries its load metric after a colon), whether shedding is on and, when the row
runs behind the prefill admission, the most requests that admission lets one prefill hold (`prefill_bound`). Each
worker has the requests the router holds on it, a state as in the all-vetoed sheet and the KV transport its
registration names (`a`, `b` or none): two workers pair when their transports are equal or one of them names none.
A decode may report a running window, with the rooms of it the decode admission has claimed (`rooms`). A row places
its requests one after another, and no request changes what the router holds. An answer is the pair, the prefill's
place in its list and then the decode's, or no pair with the role the gateway named and why: `overloaded` (an
overload shed), `unavailable`, `at_capacity` (the chosen prefill holds its bound), `no_candidates` (the role has no
worker at all) or `declined`, which no row answers. A drawn row counts how often each pair took its one request; a
pair never placed is not listed.

Two choices keep those rows replayable. No row runs under `round_robin`: the gateway starts the rotation of a
candidate set it has not seen at a shared count, so which pick comes first is not the policy's rule. Where a row
must replay pick for pick, a pool runs under `power_of_two:least_requests`, which takes the fewest requests in
flight with no draw and no state. Where a row must show whether a side's policy was asked at all, that side runs
under `random`: where the gateway places by its own rule, one pair takes every draw.

The rows of `pair_bound.json` are sequence rows of that same shape, each behind the prefill admission
(`prefill_bound`) and under `power_of_two:least_requests` on both sides, so nothing in them draws. The gateway asks
the bound of the prefills that still have a partner to go to, and of no other. A row holds one state of that rule:
no ready prefill with an open partner, where the gateway answers no pair ahead of the bound; a prefill at its bound
with the one open partner beside a prefill with room and none, where it answers `at_capacity` and the route waits;
a decode pool over its thresholds or doubted on every worker, with shedding on and off; and a prefill with room and
an open partner, which takes the request.

The rows of `pair_runtime.json` are sequence rows of that same shape too, each placed on the wire that carries one
runtime's request (`wire`, `grpc`) and under `power_of_two:least_requests` on both sides, so nothing in them draws.
A worker that is not on the sheet's one runtime names its own (`runtime`): `other`, a second known runtime, or
`unknown`. The gateway's pair index keeps two known runtimes apart on that wire and pairs a worker of no known
runtime with any, and the gateway places a pair on one known runtime ahead of every other. A row holds one state of
that order: the pair on the known runtime past two workers that hold fewer requests; its prefill at the prefill
admission's bound, where the route waits; that prefill not ready or over its thresholds, and its decode not ready,
where every pair stands; a decode pool over its thresholds on every worker, with shedding on and off; a prefill pool
over its thresholds on every worker, which the least-loaded default pairs with any partner; two known runtimes,
which pair apart; and a prefill of a known runtime with no partner on it.

The rows of `pair_named.json` are sequence rows of that same shape too. Each states the text its requests carry
under `x-smg-target-worker` (`target`) and, where its requests are retries, the pair a failed attempt was sent to
(`tried`: the prefill's place, then the decode's). A side runs under `consistent_hashing`, the one policy that reads
the header, or under `power_of_two:least_requests`, so nothing in them draws. That policy counts the number over the
workers the placement hands it: the prefills that can be sent to and have a partner that can, and the partners of
the picked prefill that can be sent to. The rows hold: both sides under the hash policy, where each side counts its
own workers, a worker that is not ready or over its thresholds is not counted, and a number past a side's workers
or a text that is no number is refused; the named prefill at the prefill admission's bound, where the route waits,
and the named decode with no free room, which is taken; a decode pool and a prefill pool over their thresholds on
every worker, which pair by load with no read of the header, the decode pool with shedding on and off; a retry,
which keeps the named side and leaves the other; the prefill side alone under the hash policy, where the decode is
its own policy's pick and keeps its admission filter; and the decode side alone, where the number counts the
partners of the prefill its policy picks, and that prefill's partners on its own runtime where a pair on one known
runtime goes first.

The rows of `pair_sticky.json` are rows of steps, under the sticky routing-key override. A row names the policy each
side runs under, the sticky map's `assignment` and its two pools, each worker as `pair_select.json` writes it. Its
`steps` are the sticky override sheet's, a side at a time: a request (`pick`: the `key` its header carries, the key
of its own `id` where its caller derived one, its `model`, and the pair a failed attempt was sent to, `tried`, where
it is a retry), a worker of a side that stops or starts being routable (`down`, `up`), the requests a side's workers
hold (`loads`), and the requests of one key in flight on them (`held`), which is the count the override's cap reads.
No request changes what the router holds: the steps do. A sequence row answers each request by its pair, and the
drawn row counts how often each pair took its last request. A side runs under `power_of_two:least_requests`, or
under `random` where a row must show that the policy was not asked. The rows hold: a key's pair kept past the
loads, apart under two models, and under the key of its request's id, which a header's key goes ahead of; a key's
turns and retries under one key and one count; a key seen first under each of the map's modes; each side's cap
alone, a pick on the pinned worker again and a pick at the cap too; each side's pinned worker down and up again,
under `delegate` and under the map's own assignment, and under `delegate` the worker placed next down in its turn,
where the side goes back to the one before; a pinned decode that is no partner of the key's new prefill,
one that pairs with both prefills, and a pinned prefill with no open partner; a retry, under both; and a pair of
which one side runs under `consistent_hashing`, which reads the key itself and leaves the other side to the map.

The drawn row of `pair_sticky.json` is recorded over 600,000 draws, a hundred times the 6,000 its replay makes. One
deviation of the recording is then a tenth of a replay's. The replay's shares are held within four deviations of the
difference of two samples of the replay's size. At a ninth that is 137 counts of 6,000, about 5.7 deviations of the
replay's own share.

The rows of `sticky_families.json` are rows of steps too, under the same override in a gateway of many routers. A
row names the main policy, the policy each side of a pair runs under, the sticky map's `assignment` and three
pools: the single workers, the prefills and the decodes, each worker as `pair_select.json` writes it. Its `steps`
are `pair_sticky.json`'s with the pool named: a single request (`single`: the `key` its header carries, the key of
its own `id` where its caller derived one, and its `model`), a token count (`count`: its `key` and its `model`),
which the pair router over HTTP places as a single request among its prefills, a pair (`pair`), a worker of a pool that
stops or starts being routable (`down`, `up`), the requests a pool's workers hold (`loads`), and the requests of
one key in flight on them (`held`). A sequence row answers a single request and a token count by the worker's
place in the pool it was placed among and a pair by its two places, and the drawn row counts how often each single
worker took its last request, over 600,000 draws as the drawn row of `pair_sticky.json`. The rows hold: a key's
worker and its pair kept past the loads, each under its own pin; a request with no key; one key apart under two
models; a key from a single request's id, which a header's key goes ahead of; a token count that keeps its
prefill beside the key's single request, and apart from the prefill of the key's pair; a prefill's one count of
the key, which a token count and a pair both read, and a single worker's cap, which moves the single request
alone; a single worker and a prefill down and up again under `delegate`, and a single worker down under the map's
own assignment; and a key seen first under each of the map's modes.

The rows of `prefix_hash.json` are sequence rows and two kinds of counted row. A row names the policy's
configuration in the gateway's own spelling: how many tokens of a prompt it hashes, the two margins of its load
bound, and the boundaries a prompt is keyed at (`cache_boundaries`) where it names any. A prompt is written as runs
of consecutive token ids, `[first, count]` each. A request carries one as `tokens`, or as `text` (each id spelled as
four hex digits, so the policy's four characters a token read the same span), a routing `key`, or nothing to hash,
with the workers an earlier attempt `tried`. A step is a pick, new loads for every worker (`loads`) or which workers
are ready (`ready`). A ring row names a request (`ring`) and lists its workers in that request's ring order, found
as a ring key's order is: the worker the request lands on with every worker ready and idle, then with the members
found so far down. Under boundaries a prompt has a key at each one it reaches, and a level row (`levels`) says how
its request's two keys stand to each other: beside the request's own ring order, which is its deepest boundary's,
the row lists the same workers in the ring order of the request's head at the shallower boundary. Two rings agree
on no pair of keys, so a replay places a prompt of its own that stands so, the first among the prompts of 300 ids
from `3000000 + 1000 * i` on. A pairs row (`prompts` with `differ_at`) places pairs of prompts on an idle pool and
counts the pairs whose two prompts took one worker, then the pairs that took two: prompt `i` of the row is `tokens`
ids from `1000000 + 1000 * i` on, and its twin holds `2000000000 + i` at the one place `differ_at`. Where the row's
prompts are `text`, each is carried as text: prompt `i` is ids from `1000 * i` on, and its twin holds `65000 + i`.
A spread row (`prompts` without `differ_at`) places `count` such prompts once each and counts what each worker
took, the largest count first, since two rings give one worker different shares. Both are written as counts over
`draws` and compared as a drawn row's shares are. Nothing in them draws: the recorder runs each twice and stops if
the runs differ. No row ties the fewest requests: between equal loads the gateway takes the first worker of its
pool, which is the pool's order and no rule of the policy.

`pair_index.json` holds a third kind, which picks nothing:

- **pair row:** a prefill pool and a decode pool, with what each worker offers a partner as the gateway derives it
  from the worker's registration (its runtime, an operator's protocol, the KV transport, the engine version, the KV
  layout facts) and the pairing key the gateway names the worker's group by. A worker that states a prepared-input
  contract has it under `prepared`; the field is left out for a worker that states none. For each of the gateway's
  two pair wires and each of its three pairing modes the row records the verdict on every prefill and decode (the
  component the pair is refused on, or none), each prefill's partners by index in the decode pool, and the refusal
  the gateway reports when no pair is left. Nothing in a row draws: the recorder builds each row twice and stops if
  the two builds differ, so a pair row is the same in every recording of one commit and replays whole or not at all.
  The replay holds a row's refusal to the row's own keys and verdicts, which replay against the crate: the crate
  keeps no refusal of its own.

`overload.json` holds a fourth kind, which picks nothing either:

- **verdict row:** one worker with its data-parallel ranks and two pairs of overload thresholds: the pair the
  gateway holds for every worker (`gateway`) and the pair the worker names for itself (`worker`). A pair is the
  queued requests summed over the worker's ranks and the mean KV usage over them, each at or above which the worker
  is vetoed; `null` leaves a signal off, and a value the worker names stands over the gateway's. A step is what the
  gateway's load monitor is handed: a poll's answer (`poll`: an entry a rank in rank order, `null` where the answer
  omits the rank), a poll that brought no report (`no_report`), a load record one rank pushed on its event stream
  (`record`), or the worker leaving the ready set (`evict`). An entry and a record carry the rank's queued requests
  (`waiting`), its KV usage (`usage`) and, where the rank reports one, the share of that usage its running requests
  hold (`active`), which the verdict then reads in the usage's place. The row records whether the worker reads as
  overloaded after each step. The monitor judges a poll by its answer alone, and an answer with no entry as no
  report. It judges a pushed record by the worker's pushed report: the ranks that have pushed, each at its last
  record or at a later poll's figures, less the ranks an answer with no entry took off it. Nothing in a row draws:
  the recorder runs each row twice, each time from a fresh monitor and a fresh worker, and stops if the two runs
  differ.

`minimum_tokens.json` and `sticky_rank.json` hold a fifth kind, whose picks are ranks of one worker:

- **rank row of `minimum_tokens.json`:** one worker with its data-parallel ranks (`ranks`), which stands for every
  rank or for the one rank `pinned` names. A step is what the gateway's rank cache is handed: a poll's answer
  (`poll`: an entry a rank in rank order, `null` where the answer omits the rank), a poll that failed (`failed`),
  the worker's loads dropped as it leaves the ready set (`evict`), or a request of `cost` estimated tokens
  (`pick`), which asks the cache's select for a rank and books its cost on the rank it takes. The gateway's
  policy forwards a request to that select and adds nothing. An entry carries the tokens
  the rank's cache uses (`used`), which is the count the gateway reads, the rank's token capacity (`capacity`)
  and, where the rank reports them, the context tokens of the requests it holds (`resident`). The row records the
  rank each request took, `null` where it found none. Nothing in a row draws: the recorder runs each row twice,
  each time from a fresh monitor and a fresh worker, and stops if the two runs differ.
- **rank row of `sticky_rank.json`:** one grouped worker, several engines behind one connection: the engines the
  worker names (`ranks`, `null` where it names no count) and the ranks its connection places a pin on (`pinnable`,
  `null` where the connection does not say). A step is a request with its sticky key (`pick`: `key`, `null` for a
  request with none). The row records the rank the gateway pins each request to under hash placement, `null`
  where it sets none and the connection places the request on any engine. A counted row asks `keys.count` keys,
  `key-0` upward: a pairs row (`pairs` true) asks each twice and counts the keys whose two requests took one rank,
  then the others, and a spread row counts what each rank took, the largest count first. Nothing in a row draws:
  a key's rank is its hash, and the recorder runs each row twice and stops if the two runs differ.
- **demand row of the four demand sheets:** a pool of regular workers under `round_robin`, whether a pool over on
  every worker is shed (`shed`), and a list of requests. A worker has its `state` (`free`, `over` or `down`), its
  `runtime` and its `transport` (`grpc` or `zmq`). Each sheet adds the
  registration's own words for its demand and, beside them, what the gateway reads of those words. On
  `media_refs.json`: the `mm_processor` label and a `supports_vision` label of `false`, then
  `processes_references`, `gateway_pipeline` and `vision`. On `context_window.json`: the `window` the model card
  states, absent where it states none. On `constraint_decider.json`: the three decoding labels, then `policy`,
  `whole_turn` and `vocabulary`. A request states its demands, each absent where it has none: the `wire` of a
  retry (a runtime and a transport), `references` with the pipeline pin of its plan (`any`, `only` the gateway's
  own pipeline, `never` it), `pixels`, `input_tokens` with `scoring_position` and `output_tokens`, and
  `decided_on`, the place of the worker the first attempt's constraint was decided on. The recorder places a
  request sixteen times the pool's size,
  so the rotation walks every worker the demands leave it. An answer is `placed`, the places of those workers in
  the row's list, or `refused`: the response's `status`, its `code`, whether it carries `retry_after`, and its
  `message`. Nothing draws: the recorder runs each row twenty times, each time from a fresh pool and a fresh
  policy, and stops if two runs differ.
- **hinted request of `media_refs.json`:** a request states `hints` where its references carry per-item
  hints, and `pixels` with them: a hint rides an image or a video reference. A worker records its
  `mm_item_hints` label where it registers one, and `applies_hints`, what the gateway reads of the label and
  the runtime.

`ruled_turns.json` holds a sixth kind, a round placed again and again:

- **turn row:** a pool of regular workers under `round_robin`, each ready and holding nothing (`workers`, their
  count), one round of requests (`round`) and how many times the round is placed (`rounds`). A request of the
  round states no rule, or a rule of its own that refuses the workers at the places `refused` names and no other:
  the candidate filter a route hands the gateway's selection with a request. The row records the workers its
  first twelve rounds went to (`first`, a round a line, a worker by its place in the pool) and, of each request
  of the round, how many of the row's rounds each worker took (`shares`). No request changes what the router
  holds. Nothing draws: the recorder runs each row twenty times, each time from a fresh pool and a fresh policy,
  and stops if two runs differ. A fresh policy starts the rotation of a set it has not seen at a count all its
  sets share, so the first worker of a rotation is the recording's own and no rule of the policy. Every row
  places 600 rounds, which leaves each share whole wherever a rotation starts. The replay holds a row share
  for share and rotation for rotation: every set of a round's requests whose recorded workers go round one
  rotation goes round the same rotation in the replay, from whichever of its workers it starts at.

`ruled_pair_turns.json` holds a seventh kind, a round of pairs placed again and again:

- **pair turn row:** a prefill pool and a decode pool under `round_robin` on both sides (`workers`, the two
  counts, the prefills' first). Every prefill pairs with every decode, and no worker holds a request. `down`
  names the workers that are not ready, a pool each, where a row states one. A request of the round (`round`)
  states no rule, or a rule of its own that refuses the workers at the places `refused` names, the prefills'
  and then the decodes'. The row records the pairs its first twelve rounds went to (`first`, a round a line,
  a pair by its prefill's place and its decode's) and, of each request of the round, how many of the row's
  rounds each worker of each pool took (`shares`). Nothing draws, and the recorder runs each row twenty times,
  as it runs a turn row. Each row's pools and round are sized so that every share is whole wherever a rotation
  starts. The replay holds a row share for share and rotation for rotation, a pool at a time.

The rows of `sticky_override.json` are sequence rows and five drawn rows in the manual sheet's shape, taken through
the routing-key override: the policy registry's own selection with the override on. A row names the policy under
the override (`policy`) and the sticky map's assignment mode (`assignment`). Each worker has the requests the router
holds on it and the routing keys with a request in flight on it. A step is a pick (the request's routing key, if it
carries one, and its `model`), a worker that stops being routable (`down`) or is routable again (`up`), new loads
for every worker (`loads`), or the requests of one key in flight on every worker from here on (`held`): the count
the override's cap reads. No row states the cap: it is the gateway's own, two requests of the key on its worker,
and the rows at one request and at two hold it. No pick moves a count: the counts move by the row's steps alone.
Under `delegate` a sequence row runs power of two over two workers with no load report, so the policy compares
both by their requests in flight and draws nothing. A round robin row holds requests alone, each run from a
fresh registry, so its rotation starts at the list's first worker. A cache-aware row states no prompt: no worker
holds a prefix of its request, and the policy places it by the requests in flight.

## The sheets

Each sheet is recorded on its own, so the commit is a column of the sheet's row and never one commit for the
directory. The sha256 is of the file as committed.

| sheet | policy | recorded from (commit) | rows | sha256 | recorder |
|---|---|---|---|---|---|
| `power_of_two.json` | power of two, under each of its four load metrics | `7b281d51c3970c29bbd040dd318e3aa50d4c540d` | 44: 24 sequence, 20 drawn | `d1410a107ca5d9ebbd700af5097e46d3a0f5964957b98b9c654e7ba25296290e` | `classic_rows.rs` |
| `least_load.json` | least load, by its tally of sends: what the requests sent to a worker since its last report weigh, held or ended, behind a report that omits them or shows them, by their size, beside another queue and a faster worker; two rows past the 8,192 sends the tally keeps one by one | `7b281d51c3970c29bbd040dd318e3aa50d4c540d` | 10: 10 sequence, 0 drawn | `f25b635d0de20a5f1da978c4f4540e425ffffa69c7702d5d12aa148890c84483` | `classic_least_load_rows.rs` |
| `manual.json` | manual, under each of its assignment modes | `1b141d03b5ca9097f54f0ebc4b95d72e810a62c3` | 14: 9 sequence, 5 drawn | `d34189025a50a7a31f925c632ce1964a09dac0baab89370e6e87c5c842db9a5a` | `classic_manual_rows.rs` |
| `prefix_hash.json` | prefix hash: a key from a prompt's prefix, from a routing key and from nothing; the load bound and where a passed key goes; how deep the key reads; the boundaries a prompt is keyed at and the hand-down between their workers | `d92647556e91a3601ef647f12ae5784df2080dc3` | 47: 31 sequence, 16 drawn | `7f64bde829f86aed7615d46a82332eaa4cd55b0cdbf1fff59ef1163b59679296` | `classic_prefix_hash_rows.rs` |
| `all_vetoed.json` | every policy, over a pool whose every usable worker is over its overload thresholds or doubted by the liveness tracker; a routing key under consistent hashing whose own worker is over them or doubted; a pool behind open circuit breakers | `342e02185362a5f7fc3b1c2faff76e15233b3ae2` | 104: 98 sequence, 6 drawn | `c0d252e295e893e49490172a4a8db218d3800c9c4e684481653261670e015e9f` | `classic_all_vetoed_rows.rs` |
| `pair_index.json` | the prefill and decode pair index, on both pair wires under each pairing mode; workers that state a prepared-input contract, another or none | `7b5a2d3dfde8ac24adc01c9a3ad84e39c487f49f` | 31 pair rows | `b6355a4204d2587b2408b0cf55932c16a3c4fef304d08eeb80ab40a9ee063a54` | `classic_pair_rows.rs` |
| `encode_pair.json` | a request with encode items: the pair, the encoders offered and each item's encoder | `2142b16e83d8fff75dd16c478bb460a24dbb2ed4` | 75: 75 sequence, 0 drawn | `ecc5dcb2549b24e83ee08abd4f661d6d54e58abc9e1a81b777945820c0a5a9bc` | `classic_encode_pair_rows.rs` |
| `pair_select.json` | the placement of a prefill and decode pair: each side under its policy, a side over its overload thresholds or doubted whole, a decode's rooms, the prefill admission's bound, the least-loaded default's own rules, a role with no worker | `beb90858007f246ae9462bd7c41be89f7c678db9` | 40: 23 sequence, 17 drawn | `dd30aa6d8e9c24b600f9b2be531975a2faf98c23cf0b298b5bd2aac2111f2e65` | `classic_pair_select_rows.rs` |
| `pair_bound.json` | the placement of a pair behind the prefill admission's bound: every prefill at its bound with no decode ready, the prefill at its bound with the only open partner, a decode pool over its thresholds or doubted on every worker, with shedding on and off, a prefill with room and an open partner | `7526c6664e4916620fad715f204d35968568e3ee` | 8: 8 sequence, 0 drawn | `a0af115d810052da2c48dc44fdb4bb5961a6c8e24dfb189f5cbdf0714d7ed426` | `classic_pair_bound_rows.rs` |
| `pair_runtime.json` | the placement of a pair on the wire that carries one runtime's request: a pair on one known runtime beside workers of none, its prefill at the admission's bound, not ready or over its thresholds, its decode not ready, a decode pool and a prefill pool over their thresholds on every worker, two known runtimes, a prefill with no partner on its runtime | `adf621bcfd7c1a7921435a008a58fc297eff6747` | 10: 10 sequence, 0 drawn | `4519479db78be320591b87ff32e7bf8b161c3a23aae6b1d17155641ea0b42e9b` | `classic_pair_runtime_rows.rs` |
| `pair_named.json` | the placement of a pair whose request names its worker: both sides, the prefill side alone and the decode side alone under the hash policy, a worker not ready or over its thresholds, a number past a side's workers, the admission's bound and a decode's rooms, a pool over its thresholds on every worker, no prefill open, a retry | `beb90858007f246ae9462bd7c41be89f7c678db9` | 23: 23 sequence, 0 drawn | `a6863d0434b0a213bc3ea4b39aedc200ba8b27da9d136164ab26018d999b69a4` | `classic_pair_named_rows.rs` |
| `pair_sticky.json` | the routing-key override on the two sides of a pair: a key's pair and its two pins, a key from a request's id, a key's turns and retries, a key seen first under the map's modes, each side's cap, each side's pinned worker down and the worker placed next down in its turn, a pinned decode that is no partner of the new prefill, a retry, a side under the hash policy | `0a3b3bfdf5b4a5789fc5b4b7e4ee216f84996318` | 25: 24 sequence, 1 drawn | `a5a522ce1d715fb25c0220e8d7f197e81dc9105e48893d76a8b3262541518994` | `classic_pair_sticky_rows.rs` |
| `sticky_families.json` | the routing-key override on one key in a gateway of many routers: a key's single request and its pair under their own pins, its token count under the single request's, a key from a single request's id, a token count beside the single request and apart from the pair's prefill, a prefill's one count of the key, a single worker's cap, a single worker and a prefill down, a key seen first under the map's modes | `670e901da5fa6592a748534ef9c52c40753ff733` | 14: 13 sequence, 1 drawn | `1cad6b998e945ba9da0ad3a49d4415167b9c71d2c2489fcbba090edf5165fc86` | `classic_sticky_families_rows.rs` |
| `overload.json` | the overload verdict of one worker: the gateway's thresholds and the worker's own, a poll's answer, a poll with no report, a pushed record, an eviction | `436f0c8c5725b0a408b990003d76eaddc72c4be4` | 25 verdict rows | `29c10ee8876e53d23a824a3b7bd0481efd118e8ac5a0d2822477729f6e21283a` | `classic_overload_rows.rs` |
| `bucket.json` | bucket: a size's range and its worker, the hand-down when that worker is not offered, the two parts of the balance rule, the window a booking leaves, the adjustment's cut, a worker that joins or leaves, a worker an update takes off its model and gives back, a model whose workers all left, a pool nobody listed | `972991f5a960b3161eef854921aefb27cd661b29` | 23: 22 sequence, 1 drawn | `ce0afcbbb54ba0de47db0c39d98c98c02a72f3ce1c428093f8266565ff311209` | `classic_bucket_rows.rs` |
| `minimum_tokens.json` | the minimum-tokens rank of one worker: a poll's answer, a rank it omits, an answer with no token capacity or no entry, a failed poll, an eviction, a worker that stands for one rank, used tokens beside context tokens | `615542c4c69bb28fb3cb3e9e4ee29a8e2be0a7bc` | 18: 18 sequence, 0 drawn | `1ab41e023fa4f9b507860655a3d917aee68686479d09eaa3b1e9cf8e71d56139` | `classic_minimum_tokens_rows.rs` |
| `sticky_rank.json` | the rank of a sticky key on one grouped worker under hash placement: a key's rank, a request with no key, a worker of one engine or of no count, the ranks a connection places a pin on, how the keys keep and spread | `615542c4c69bb28fb3cb3e9e4ee29a8e2be0a7bc` | 8: 6 sequence, 2 drawn | `d8663087d143cb6d8f46777b2abf6b38e16153fb738c33240c8c7473c86805af` | `classic_sticky_rank_rows.rs` |
| `retry_wire.json` | the wire of a retry: the runtime and the transport its retained plan was built for, a wire whose workers are down or over their thresholds, a wire no worker is on | `a4935a5acd15151641b1988e234016a95fd172da` | 8 demand rows | `5ab9e99211e10b2fd8e0d3fd8400fe207cfc9adc8e7b1603dd13c70177d7128c` | `classic_hard_demand_rows.rs` |
| `media_refs.json` | media by reference and pixel media: the workers that process references, the pipeline a plan pins, the workers that apply per-item hints, the vision encoder, and each refusal where a demand leaves nobody | `4b858cc724bf9ded3b911a4b39c83db0229b78ec` | 12 demand rows | `2ee017f01ab252b600bc7d4b2d43762aa47703cbbf2d55bf16e20163572c6c92` | `classic_hard_demand_rows.rs` |
| `context_window.json` | the context window: the input and the completion budget each against the window, a scoring position, an unknown window, the widest window a refusal names | `a4935a5acd15151641b1988e234016a95fd172da` | 8 demand rows | `bf49bf479afab2621fa118ea07c35ff21cbbd0b06dcb499fa1d1318bd60e0f62` | `classic_hard_demand_rows.rs` |
| `constraint_decider.json` | the constraint's decider on a retry: the workers that decide a constraint as the first attempt's worker did, and the pool's answer where none is left | `a4935a5acd15151641b1988e234016a95fd172da` | 5 demand rows | `5008922d28db1276f4a202de44b24935b8f10fe8d3581a0e9483d597358493c0` | `classic_hard_demand_rows.rs` |
| `cache_aware.json` | cache aware in single placement, under each of its three matchers: a holder kept, the count gate and its spill, its factor under the command line's defaults, a margin under its floor, a miss, a match at the threshold, a holder tried or not usable, the two KV gates, a request that ends, the blocks a worker stores and removes, a selection temperature over holders of one depth and of several, an overlap decay over holders with a backlog, an accounting time over a dispatch no worker reported yet, the uncached credit over a holder of the whole prompt, a holder of a part of it and a spill | `0b32fe727eb9b43098f64b29c3a001b03de9ac15` | 59: 53 sequence, 6 drawn | `4bcbac1bd76c60984011952bc6dc1daa593b77528f542865baab20a48a0e9616` | `classic_cache_aware_rows.rs` |
| `sticky_override.json` | the routing-key override over a policy that reads no key: a pin under the cap and under its model, a key seen first under the map's modes and under `delegate`, each pin order after a failover, and at the cap a pin that follows, a pick on the pinned worker again, a pick on a worker at the cap, every worker at the cap, no other worker routable; a request with no key beside a pinned key under `delegate`, over round robin, random, power of two and cache-aware | `c75b44dee16c6b1d7c1f070be1494e96923ec12b` | 22: 17 sequence, 5 drawn | `033535cbd1d5e450d841c742178a9ebbf0db917b4cf768c38797f8cd74db6d54` | `classic_sticky_override_rows.rs` |
| `ruled_turns.json` | round robin under a request's own rule: ruled requests in a row, a rule that refuses the first worker and one that refuses the last, plain requests beside a ruled one, a rule that takes every worker, two rules, a rule that takes one worker, a rule over five workers | `dff3ce8ab0dd005f17cba68aa4a6f5442395e775` | 8 turn rows | `065e14bee0a0d9ab163ab5fe5ca8dbff2b0861c4cff94250fbffed94095c55de` | `classic_ruled_turn_rows.rs` |
| `ruled_pair_turns.json` | round robin's turns of a pair under a request's own rule: ruled pairs in a row on each pool, a rule that refuses the first worker and one that refuses the last, plain pairs beside a ruled one, a rule that takes every worker, a rule that narrows both pools, two rules, a rule that takes one worker of each pool, a rule over five decodes, a worker the rule takes that is not ready | `943e7a38df052f1df4334169003746235338cc14` | 15 pair turn rows | `ed2ad78e253187288b71cf3916e3fe16d37eab9eb129c64b4dad7b9bad38018a` | `classic_ruled_pair_turn_rows.rs` |

## Recording

A recorder is an ignored test of the crate that holds the code it runs: a test module beside that code, so it reads
the code by the code's own functions. Run one with the output directory and the commit it runs at, from the
repository's root:

```bash
CLASSIC_ROWS_OUT=$PWD/crates/grand_central/tests/classic/sheets CLASSIC_ROWS_COMMIT=<commit> \
  cargo test -p smg --lib policies::classic_rows -- --ignored --nocapture
```

The overload and minimum-tokens sheets' recorders are tests of the worker crate: their commands name
`-p smg-worker --all-features` where the others name `-p smg`.

After recording `worker_selection::classic_hard_demand_rows` into `crates/grand_central/tests/classic/sheets`,
move `media_refs.json` to `crates/grand_central/tests/unit/worker_host/found/media_refs.json` so no duplicate
copy stays in `crates/grand_central/tests/classic/sheets`.

| sheet | test path |
|---|---|
| `power_of_two.json` | `policies::classic_rows` |
| `least_load.json` | `classic_rows::classic_least_load_rows` |
| `manual.json` | `policies::classic_manual_rows` |
| `prefix_hash.json` | `policies::classic_prefix_hash_rows` |
| `all_vetoed.json` | `policies::classic_all_vetoed_rows` |
| `pair_index.json` | `routers::common::pair_index::classic_pair_rows` |
| `encode_pair.json` | `worker_selection::classic_encode_pair_rows` |
| `pair_select.json` | `routers::common::classic_pair_select_rows` |
| `pair_bound.json` | `classic_pair_select_rows::classic_pair_bound_rows` |
| `pair_runtime.json` | `classic_pair_select_rows::classic_pair_runtime_rows` |
| `pair_named.json` | `classic_pair_select_rows::classic_pair_named_rows` |
| `pair_sticky.json` | `classic_pair_select_rows::classic_pair_sticky_rows` |
| `sticky_families.json` | `classic_pair_select_rows::classic_sticky_families_rows` |
| `ruled_turns.json` | `classic_pair_select_rows::classic_ruled_turn_rows` |
| `ruled_pair_turns.json` | `classic_pair_select_rows::classic_ruled_pair_turn_rows` |
| `overload.json` | `load::monitor::classic_overload_rows` |
| `bucket.json` | `policies::bucket::classic_bucket_rows` |
| `minimum_tokens.json` | `load::monitor::classic_minimum_tokens_rows` |
| `sticky_rank.json` | `request_execution::classic_sticky_rank_rows` |
| `retry_wire.json` | `worker_selection::classic_hard_demand_rows` |
| `media_refs.json` | `worker_selection::classic_hard_demand_rows` |
| `context_window.json` | `worker_selection::classic_hard_demand_rows` |
| `constraint_decider.json` | `worker_selection::classic_hard_demand_rows` |
| `cache_aware.json` | `policies::classic_cache_aware_rows` |
| `sticky_override.json` | `policies::classic_sticky_override_rows` |

The pair sheet's recorder is a child of the pair index and reads a pairing descriptor by its readers, so it records the
descriptor the gateway derived and never a second reading of the registration. The encode sheet's recorder is a
child of the gateway's worker selection stage: it runs the stage's own selection, and it wraps the encode policy to
write down each call (the encoders offered and the key) and passes every call on unchanged. The pair placement
sheet's recorder sits beside the placement it calls and builds its pools, policies and pair index with the gateway's
own types. The bound sheet's recorder, the runtime sheet's and the named sheet's are children of that recorder and
build their rows on the same bed; the pair placement sheet's filter runs them too, and each writes its own sheet,
whose rows draw nothing. A runtime row's bed dials its workers on the wire the row names and gives each the runtime
it names. A named row's requests carry the row's text under the header, and its retries the two engines the row
says a failed attempt was sent to. The
sticky pair sheet's recorder is a fourth child on that bed, which that filter runs too, with the policy registry
built again under the override and a fresh sticky map: each request carries its key in the routing key header or as
the key of its id, a step writes the worker objects, and one of its rows draws. The
sticky families sheet's recorder is a fifth child on that bed, which that filter runs too. It puts a pool of single
workers under the same registry and the same sticky map, and places a single request and a token count by the
gateway's selection of one worker and a pair by the pair's placement; one of its rows draws. The
ruled-turn sheet's recorder is a sixth child, which that filter runs too. It takes the bed's model and its
writer alone: its pool is single workers under a fresh `round_robin` registry, each request is placed by the
gateway's selection of one worker, and a rule is that selection's own candidate filter. The
ruled-pair-turn sheet's recorder is a seventh child, which that filter runs too. It takes the bed whole: two
pools under `round_robin` on both sides, each request placed by the pair placement, and a rule is that
placement's own candidate filter. The
overload sheet's recorder is a child of the load monitor's module, so each step enters the monitor
through the monitor's own functions and the verdict is read off the worker the monitor wrote it on. The bucket
sheet's recorder is a child of the policy's own module and stands in that policy's directory: the adjustment and
the window are the policy's private state, and a module beside the policy's could reach neither.
The minimum-tokens sheet's recorder is a child of the load monitor too: each step reaches the rank cache by the
recorder's own repeat of the hand-over the monitor's poll loop makes, and each request asks the cache's select,
which the policy forwards to. The sticky rank sheet's recorder is a child of the stage that sends a request to its
worker, and calls the stage's own pin. The four demand sheets of the gRPC pipeline share one recorder, a child of the
worker selection stage: it calls the two functions a first attempt and a retry both call for a single worker, the
selection and the refusal where it names nobody, and writes one sheet a demand.

A sheet is never edited by hand. A new recording replaces the whole sheet and its row in the table above, in one
pull request that names the commit and says which rows moved: a sequence row moves only when the policy's
behavior did, and the drawn rows are a new sample.

## Reading

The crate's replay reads this directory, every run of its suite with the `in-process` and `worker-host`
features:

```bash
cargo test -p smg-grand-central --features in-process,worker-host --test classic_rows
```

A few rows of each sheet a module replays are also copied into the crate's test source, and the replay holds each
copy to its sheet.

`retry_wire.json`, `media_refs.json`, `context_window.json`, `sticky_rank.json` and
`encode_pair.json` replay over worker objects, which the `in-process` feature brings. The encode sheet's fleets are
decided by the engine's entry for an encode request over three lists of worker objects.

`overload.json` replays through the worker crate's load monitor, built as a host of the engine over worker lists
builds it, which the `worker-host` feature brings.

`minimum_tokens.json` replays through the rank cache of that load monitor, behind the same feature.

## Limits left

A limit is a recorded row the replay does not decide as recorded, with the reason. The replay names each one and
fails once the reason no longer holds.

- `power_of_two.json`: one row is decided apart, and the replay names it with the outcome the crate gives. Under
  `resident_tokens:<n>`, classic divides resident tokens by `running + queued` and adds no queued token work. The
  crate derives mean context from running requests alone and adds queued token demand above resident running tokens
  (`resident-tokens-the-mean-context-counts-the-queued-requests-with-the-running`). The other 43 rows replay.
- `least_load.json`: none. All 10 rows replay, two of them past the 8,192 sends a tally keeps one by one. No
  row records the far bound: a rank with 49,152 folded sends folds no more and lets go the oldest sends
  outside its folds, where the gateway counts on.
- `all_vetoed.json`: none. All 104 rows replay.
- `pair_index.json`: none. All 31 rows replay.
- `encode_pair.json`: all 75 rows replay. In the twenty-six that place items by consistent hashing a key's
  encoder is not held to the recorded one on the engine's own ring: two rings place no key alike. There the replay
  holds each key to the encoders it was offered, equal keys to one encoder and the chunks of a spread to an encoder
  each. Each of the twenty-six replays a second time on a lent ring, and there every key is held to its recorded
  encoder. Sixteen of them are of the `prepared_input` form, and their lent ring is the gateway's own, as the row
  records it.

  The three rows under the sticky routing-key override replay through the one call of a host in process, under
  the document a gateway's routing settings give for the row: the pair pick for pick, a kept pair past the
  loads that would move it.
- `pair_select.json`: none. All 40 rows replay, a refusal by its reason and its role. The pair's decision judges
  one list for its refusal, as the gateway's selection does.

  Two rows are named in the replay. In one the only ready prefill's partners are all over their thresholds,
  beside a free decode of another transport: the gateway answers unavailable. In the other every prefill is over
  its thresholds under a policy that weighs load against cache affinity itself (`cache_aware`), and every decode
  is down. There the gateway refuses for the prefill's role.

  The seven rows of such a policy replay. Where it does not shed, the gateway lifts the overload veto for such
  a policy and lets it place. A prefill profile one of whose scorers says the same of itself runs with that
  veto lifted, under a binding that steers.
- `pair_bound.json`: none. All 8 rows replay.
- `pair_runtime.json`: none. All 10 rows replay.
- `pair_named.json`: none. All 23 rows replay, through the one call of a host in process. Of a refusal the replay
  holds why and the role, as the pair placement's does. The gateway's `declined` is the engine's shed under
  `target-worker`, and its role is the side that shed names.
- `pair_sticky.json`: none. All 25 rows replay, through the one call of a host in process, under the document the
  routing settings give for the row. Two are pairs with one side under `consistent_hashing`: the gateway's sticky
  map places the other side alone, and the settings' rule names that side.
  - The gateway lends the engine its own ring, and the sheet does not record it. The replay lends those two rows
    a ring built from their answers.
  - No step of those rows takes a key's owner on the ring down. Two rows of the replay's own do, and bring it
    up again.
- `sticky_families.json`: none. All 14 rows replay, through the one call of a host in process, under the document
  the routing settings give a gateway of many routers for the row. The replay places a token count as the pair
  router over HTTP does: a single request over the prefill list.
- `overload.json`: none where the worker is one object for all its ranks, as the recording gateway held it. All 25
  rows replay there, verdict for verdict, through the worker crate's load monitor. The replay builds the holder of
  worker objects with the calls a controller builds its own with, and writes the row's worker into the store the
  holder follows. It hands the monitor each step: a poll through the monitor's poll of the worker's group, a pushed
  record through the record's own entry, and an eviction as the worker's row leaving the ready set. It reads the
  verdict off the worker object, where the engine reads it: the engine judges no load.
  Eleven of the 14 rows of several ranks answer apart where each rank is a worker object of its own, as a
  registration of several ranks lays them. The replay runs those 14 rows a second time in that layout and names
  the eleven, each with the verdict on each rank's object. One rule holds all eleven: there the monitor judges a
  rank's object by its own rank's figures, not by the queue summed and the usage averaged over the engine's ranks.
  Two ranks that queue 4 requests each under a threshold of 8 are vetoed as one worker and not as two
  (`the-queue-vetoes-at-its-count-and-above-summed-over-two-ranks`). Under a usage threshold of 0.5 a rank at 0.5
  is vetoed alone where the mean over both ranks is 0.375 and the one worker is not vetoed
  (`the-usage-vetoes-at-its-mean-and-above-over-two-ranks`). A rank's object states the address, the engine's
  address, the rank and the width that the worker crate's builder gives a rank worker, which a gateway that
  registers each data-parallel rank as a worker builds its workers with.
- `manual.json`: all 14 rows replay. One row asks a pair a role at a time,
  `manual-one-key-pins-apart-under-the-prefill-and-the-decode-role`, and the crate decides a pair once: the replay
  joins a prefill step and the decode step behind it into one decision, whose prefill side reads the pool as it
  stood at the prefill step.
- `prefix_hash.json`: two rows are decided apart, each by the key this crate reads, and the replay names both with
  the outcome the crate gives. The gateway hashes a prompt's own tokens. A key here is the hash of a request's last
  whole block of the view's block size, made by the host that feeds the request. So the tokens past that block are
  outside the key (`the-last-token-of-a-prompt-under-256-tokens-is-in-the-key`), and a request under one block has
  no key and is placed as one with nothing to hash, on the fewest requests
  (`a-ten-token-prompt-keeps-its-key-s-worker-over-the-fewest-requests`). The other 45 rows replay.
- `bucket.json`: one row is decided apart, and the replay names it with the outcome the crate gives. The gateway
  lists a worker in a model's bucket at a registration alone. A worker that serves its model again behind a
  registration it missed is offered by its callers, and the gateway places no size on it until another worker
  registers. The crate lists it at the first decision whose view shows it, behind the others, and splits the sizes
  evenly again (`a-worker-away-at-a-registration-is-listed-no-longer`). The other 22 rows replay. The replay
  reports a `join` to the engine as a host in process reports a registration, and an `unserve` as the model that
  left the worker's id.
- `cache_aware.json`: one row is decided apart, and the replay names it with the outcome the crate gives. Under
  the uncached credit the gateway books a remainder for a pick among the deepest holders its count gate keeps,
  and the whole prompt for every other pick. The crate counts a send by what its worker holds of the prompt,
  by the decision's own statement, after a spill too
  (`events-under-the-uncached-credit-a-spill-is-booked-the-whole-prompt`). The other 58 rows replay.
- `sticky_override.json`: none. All 22 rows replay. The six rows with a request that carries no key replay a
  second time through the one call of a host in process, over worker objects. The round robin row is held to
  its recorded turns from the row's own first pick: a rotation starts where its policy first sights its list.
- `minimum_tokens.json`: none through the load monitor's rank cache. All 18 rows replay there, rank for rank.
  A row records the rank the load monitor's rank cache gives a request
  on a worker that stands for several ranks: an answer of the host's own code, asked after the pick. The crate's
  store listed a row a rank and decided these rows by rules of its own, eight as recorded and ten apart, until the
  replay stopped reading that store.
  The replay builds the monitor as the overload sheet's replay does and hands it each poll, failed poll and
  eviction. It asks the monitor's rank cache for each request's rank, with the worker as one object for all its
  ranks, or as the object of its one rank in the three rows that say so.
  It does not replay the engine's pick among rank objects, and these rows are not that pick's answers. The engine
  serves no rank option: `refuse_unsupported` in `src/document/routing_settings.rs` refuses the gateway's, and
  where each rank is a worker object the engine picks among them by its profile.
  Three of the ten rows answer apart under the engine's pick among rank objects,
  by rules of its scorer and picker. There a rank is scored by the
  context tokens of its requests, not by the tokens its cache uses
  (`the-used-tokens-decide-where-a-rank-holds-fewer-context-tokens`,
  `a-rank-that-reports-no-context-tokens-is-a-rank-by-its-used-tokens`), and equal ranks are drawn, where the
  gateway takes the lowest (`equal-ranks-go-to-the-lowest-rank`).
- `sticky_rank.json`: four rows are decided apart. The gateway sets no rank on a request with no sticky key, on a
  worker of one engine or of no count it knows, and on a key whose hash rank its connection places no pin on: the
  connection then places the request on any engine. The replay lists a worker object a rank, and the engine over
  worker lists gives every request one of them, a
  key's owner on the ring of the ranks its host lists and the picker's draw for a request with no key
  (`a-request-with-no-key-takes-no-rank`, `a-worker-of-one-engine-takes-no-rank`,
  `a-worker-that-names-no-count-takes-no-rank-where-its-connection-says-none`,
  `a-key-whose-rank-the-connection-places-no-pin-on-takes-none`). Two hashes place no key alike, so a key's rank
  here is not its rank there: a row of steps replays when the requests of one key share one rank and a request
  with no rank there has none here. The other four rows replay so, the pairs row count for count and the spread
  row share for share.
- `retry_wire.json`: every row replays. A worker states its runtime as a number of its registering host's, and
  a retry demands the number of its plan's runtime, so the replay numbers a row's runtimes itself, one a
  spelling on each transport: a retry stays on its wire by that number alone, and its pool is one list
  whatever transports its workers dial.
  A refusal replays by its `status` and its `code`. The crate sheds under a reason and a stage's
  name, and the replay keeps the gateway's words for each: a model no worker serves and a wire no worker is on
  are no model, a pool over its thresholds on every worker of the wire is overloaded where shedding is on, and
  any other pool left nobody is unavailable. The `message` and `retry_after` are no part of a decision.
- `media_refs.json`: every row replays. The engine keeps no demand for per-item hints. A request with `hints`
  states them as its host's own rule for a worker: one that meets the request's demands and applies hints. A
  shed under that rule is the gateway's 400 for hints.
- `media_refs.json`, a request with `hints`: it replays over workers that are ready and under their
  thresholds, as its two rows record them. The gateway judges the hints ahead of a worker's state. So does the
  engine under the bed's picker, which takes turns. Under a picker that keeps no order its first decision sheds
  for a worker's state before any rule is asked.
- `ruled_turns.json`: none. All 8 rows replay, through the one call of a host in process, on two roads: under
  the `round_robin` preset as it ships, and under that preset with `least-load` behind its picker, which a
  whole decision decides. A rotation is held from whichever of its workers it starts at: a fresh engine starts
  a set at a worker of its own, as a fresh classic policy does.
  The sheet's pools are healthy and its requests are single. It records no worker that is not ready, no
  request held to a wire, and no pair or encode request under a rule.
- `ruled_pair_turns.json`: none. All 15 rows replay, through the one call of a host in process, on three
  roads: as a pair under the `round_robin` pair presets, and as an encode request under the encode presets,
  with no item and with one. A rotation is held from whichever of its workers it starts at.
  The rule of every row takes a worker of each pool. The sheet records no rule that takes no worker of a
  pool, no request held to a wire, and no worker over its thresholds.
- `context_window.json`: every row replays.
- `constraint_decider.json`: every row replays. A worker states its decoding class as a number, and a retry
  demands its first worker's number. The gateway judges overload over every ready worker of the pool, whatever the
  engine's reason. So a retry whose class alone is over its thresholds is unavailable where shedding is on.
