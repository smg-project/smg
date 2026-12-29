# Route by cache

<!-- documents: 4 -->

This page is for an operator whose workers keep a prefix cache: each worker keeps, in its KV cache, what it computed for the prompts it served.
A later prompt that starts the same way skips that part on the same worker, so it pays to send the request there.

Grand Central reads a prompt in blocks of tokens, 16 tokens to a block by default, and the head of a prompt is its first blocks.
On this page a worker that has part of a prompt's head cached is a holder of it, and that part is its match.
Read [How a decision works](how-a-decision-works.md) first, and [the policy spec's page](policy-spec.md) for the shape of a spec.

## Three ways to route by cache

Grand Central has three presets for it:

| Preset | How it places a request | What it needs |
|---|---|---|
| `cache_aware` | On a holder with the longest match, unless that worker is too busy. | A record of what each worker has cached. |
| `prefix_hash` | On the worker that owns the prompt's first 256 tokens on a hash ring. | No record of the workers' caches. |
| `consistent_hashing` | On the worker that owns the request's routing key on a hash ring. | A key on the request. |

`cache_aware` is the gateway's default policy.
`prefix_hash` and `consistent_hashing` keep a prompt or a key on one worker, with no record of what that worker has cached.
A hash ring gives each key one owner among the workers, and the next worker on the ring when the owner cannot serve.
[Presets](presets.md) has every preset's rules.

## `cache_aware`

This is the preset's spec:

<!-- preset: cache_aware -->
```yaml
apiVersion: smg.policy/v1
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

Each scorer has one task:

| Scorer | What it does here |
|---|---|
| `prefix-affinity` | Favors the holders with the longest match. |
| `warmup-slice` | Sends a share of the requests that no worker has cached to new workers, or to workers whose cache is small. |
| `kv-pressure` | Sets limits on KV usage that the two stages above obey; written with no settings, the limits are off. |
| `least-load` | Orders the workers by their estimated wait. |

With a sample of 16, the picker `best` scores a random sample of the pool rather than every worker, once the pool has more than 32 [worker rows](worker-rows.md).
A holder of the prompt's head joins the sample, and so does a warming worker: a new one, or one whose cache is small.
[`best` with a sample](stages.md#best-with-a-sample) has the rules.

### Where `prefix-affinity` learns what a worker has cached

The stage reads two records of what the workers have cached.
Cache events are a worker's own reports of the blocks it has cached, and Grand Central keeps them in an index for each model.
The record of sent prefixes is Grand Central's own note of the prefixes that a profile sent to each worker.
The stage's `source` setting chooses between them:

| `source` | What the stage reads |
|---|---|
| `index` | The cache events alone. |
| `predictor` | The record of sent prefixes alone. |
| `merged` (the default) | Both; the next table says what a request reads. |

Under `merged` and a `tree` index, a request that is not one side of a [prefill-decode pair](policy-spec.md#prefill-and-decode) reads what this table says:

| The request | The model's index of cache events | What the stage reads |
|---|---|---|
| Has token ids | Holds at least one block | The cache events alone: a worker with no block in the index matches nothing. |
| Has token ids | Holds no block | A tree of the prompts sent, kept by the program that runs Grand Central; with no such tree, no holder. |
| Has only its text | Either | A tree of the prompts sent, kept the same way; with no such tree, no holder. |

Cache events are blocks of tokens, so a request that has only its text is never matched against them.
Under this preset an SMG gateway keeps two such trees, one of token ids and one of text.
A standalone service keeps one tree for both kinds of request.
The stage reads it for a request with token ids only while the index holds no block, and for a request with only its text whatever the index holds.
[The `index` block](#the-index-block) bounds those trees.

The exception is a profile that is named no rows.
Such a profile holds a [plugin](policy-spec.md#plugins)'s stage, a host-registered stage that is shown the whole pool, or two `warmup-slice` windows of different rules.

For the second row such a profile reads the tree for a request that carries no list of block hashes.
For a request that carries its list it reads the record of sent prefixes.
An SMG gateway's request carries none, unless a stage of the spec reads the hashes itself.
Such a stage is `consistent-hash` with `prefix_tokens`, a binding's `match.uncached_tokens`, or a plugin's stage that declares the hashes.
For the last row it reads the record of sent prefixes.

For one side of such a pair, the stage decides worker by worker.
A worker with blocks in the index is matched by its cache events, and any other worker by the record of prefixes sent to it.
A side's request with only its text is matched by that record for every worker.
An SMG gateway also keeps a tree of the prompts sent to each side's workers, and a standalone service keeps none.
While the index holds no block, the gateway matches a side's request that has token ids in that tree alone, and the service by the record.

Under a `hash` index and this preset, an SMG gateway finds the holders of a request outside a pair in its own map of where earlier prompts were sent.
It reads no cache events for such a request, and [Index](policy-spec.md#index) has the map's rules.

With an `accounting_ttl_ms` above zero, a request of the table's first row reads the record too: a sent prefix counts for its worker before the worker reports the blocks.
The setting has no effect under a `hash` index, or under another `source`.

Only gRPC workers send cache events.
An SMG gateway asks a gRPC worker for them where the running spec reads cache events for requests of that worker's model and role.
A standalone service follows the same rule for a worker that it discovered itself, and asks a registered worker where its [`RegisterWorker`](service.md#the-calls) call sets `WorkerSpec.signals.events`.
[`prefix-affinity`](stages.md#prefix-affinity) has the stage's full rules.

### `prefix-affinity`'s settings

| Setting | Default | What it does |
|---|---|---|
| `threshold` | 0.3 | A match from the record of sent prefixes must cover more than this share of the request; a match from cache events counts at any length. |
| `decay` | 0: off | The tokens waiting in a holder's queue lower its match, so a busy holder is preferred less. |
| `temperature` | 0: off | The stage picks at random which match comes first, favoring the longest. |
| `source` | `merged` | As in the table above. |
| `accounting_ttl_ms` | 0: off | A sent prefix counts for its worker for this many milliseconds, before the worker reports it. |
| `spill.rel` | 1.5 | The first spill bound: this multiple of the workers' mean of requests in flight. |
| `spill.abs` | 64 requests | The cap of the second bound's margin, which is twice the mean's square root, rounded up, and 4 at the least. |
| `spill.prefix_margin_tokens` | 0 | Raises a holder's margin to one request for every N tokens of its match, N being this setting, under the same cap; at 0 the match is not counted. |
| `spill.uncached_credit` | `false` | With `true`, a send to a holder counts only its prompt's part outside the match, for `least-load`, the `sent.` terms of `least-cost` and `has-room`, and a stage its host [registers](extending.md#register-a-rust-stage). |

A holder stops being preferred where its requests in flight pass both spill bounds: `spill.rel` times the mean, and the mean plus the margin.
At a mean of 16 requests in flight both bounds are 24: 1.5 times 16, and 16 plus a margin of 8.
Load then decides where the request goes.

The longest match also stops deciding where unread text waits: prompt text that a worker's queue holds and its cache does not.
Where more than 1,024 unread tokens wait at a worker with the longest match, each worker gets a price instead.
The price is what the request adds to the waiting of all requests there.
It grows with the unread text in the worker's queue and with the part of the prompt that this worker must still read.
So a worker that holds nearly the whole prompt is nearly as cheap as one that holds all of it.

The workers with the lowest price come first, together with those within a margin of it: one more mean prompt, 1,024 tokens, in its queue.
Among them the load decides.
A worker past a KV limit gets the price of one that holds nothing.
For example:

- A new agent task has 3,100 tokens, 1,100 of them shared instructions.
  Once 1,024 tokens wait at each worker that holds them, a worker without a queue is as good, and from about 2,700 on it is better.
- A long session that adds 250 tokens to 16,000 stays at its worker even behind 100,000, unless another worker holds nearly as much.

A session that moves makes a worker read a long text again, so its queue grows, and its own sessions would leave in turn.
What this gateway sent a worker since its last report counts as unread too, each request at most with the text that this one would read there.

This rule reads load reports that cover a whole worker and state its waiting tokens, and it has no setting.
Where a request has more than 64 workers to choose from, the rule compares 64 at most, drawn anew for each request.
A profile has it with the scorers `warmup-slice`, `prefix-affinity`, `kv-pressure` and `least-load` alone, in this order.

`spill.uncached_credit` changes no spill bound: it changes what a sent request adds to [the count of sent tokens](route-by-load.md#requests-sent-since-the-last-report).
The rule on unread text above reads that count too.
The part that it counts is never less than `least-load`'s `mean_prefill_tokens`, 1024 by default, nor more than the whole prompt.
So a prompt of 5,000 tokens with 4,500 of them matched counts as 1,024 tokens, not 500.

The random pick under `temperature` uses the worker's id and the decision's seed, a number that an SMG gateway draws anew for each decision.
So the same request sent again can get another pick.
A kept [decision record](watch-it.md#read-one-decision) states the seed as `decision.trace.seed`: a program that calls Grand Central itself with that seed, over the same workers, gets the same pick.
`decay` leaves a holder with no load report alone.
Each request sent starts the `accounting_ttl_ms` time again.

### The KV limits

`kv-pressure` sets two limits on active KV usage, the share of a worker's KV cache that its running requests use:

| Setting | Default | What it bounds |
|---|---|---|
| `spread` | 1 | A worker's KV usage above the emptiest worker's. |
| `ceiling` | 1 | A worker's own KV usage. |

- Where a worker that `prefix-affinity` would prefer for a request is past either limit, it prefers none for that request, and load decides.
  Every other request keeps the worker that holds its prefix.
- Behind a long queue, such a worker is first priced as if it held nothing.
  So a worker with room that holds part of the prompt is preferred to it.
- `warmup-slice` passes over a worker past either limit: it gives that worker no share of the misses, and counts it neither as a holder nor as the least loaded.

A limit at 1 or above is off, so the stage written with no settings leaves both off.
A profile has one pair of limits: two `kv-pressure` entries in one profile must write the same limits, or the spec is refused.

### `warmup-slice`'s settings

A miss is a request whose cached share is at or under `miss_share`, or whose longest match is 4 blocks or fewer and under half the prompt.
A hit is any other request.
A worker is warming while it is young or its cache is thin, and the settings say when:

| Setting | Default | What it does |
|---|---|---|
| `secs` | 60 | A worker is young until this many seconds have passed since it joined or its index has grown by `blocks` blocks, whichever comes first; 0 turns the age rule off. |
| `blocks` | 1024 | The index growth that ends a worker's youth, in blocks, and the median index size from which the thin-cache rule applies. |
| `thin_ratio` | 0.5 | A cache is thin while its index is empty or under this share of the median index size; 0 turns the thin-cache rule off. |
| `share` | 0.25 | The share of the misses a warming worker can take (below) that go to it: one in four at 0.25. |
| `divert_every` | 8 | At most one hit in this many goes to a thin worker; 0 turns this off. |
| `miss_share` | 0.3 | The cached share of a prompt at or under which a request is a miss. |

A warming worker gets a miss only while no eligible peer has fewer requests in flight.
While the model's index of cache events is empty, nobody warms: not a single request, and not one side of a [prefill-decode pair](policy-spec.md#prefill-and-decode).
A request of text, or one that states no prompt, warms nobody either.

## `prefix_hash`

This is the preset's spec:

<!-- preset: prefix_hash -->
```yaml
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
profiles:
  prefix_hash:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          weight: 8
          prefix_tokens: 256
          bounded_load: { factor: 1.25, abs_margin: 10 }
      - least-requests
    pick: best
bindings:
  - match: { model: "*" }
    profile: prefix_hash
```

A request with an `x-smg-routing-key` header is placed by that key.
A request with none is keyed by its prompt's first `prefix_tokens` tokens.
Two prompts that differ anywhere in that prefix usually get different keys, so they spread over the workers.

An SMG gateway keys a prompt by exactly its first `prefix_tokens` tokens, or by all of them where the prompt is shorter.
Where it has only a prompt's text, it counts four characters to a token.
A standalone service's own ring keys a prompt through the last whole block in those tokens instead.
On that ring a prompt shorter than one whole block has no key, and `least-requests` places it.
[In remote mode](#in-remote-mode) says which of the two rings places a prompt there.

`bounded_load` skips a key's owner whose requests in flight exceed both `factor` times the workers' mean and that mean plus `abs_margin`.
Its `factor` defaults to 1.25 and its `abs_margin` to 10, once `bounded_load` is written.
`least-requests` places a request that is left with no owner.
The ring's next worker gets the key of an owner that is down or was already tried.

In a standalone service's spec, `prefix_tokens` must cover at least one whole block, and at most `view.max_block_hashes` blocks, 4,096 by default.
An SMG gateway applies neither bound to the preset's `prefix_tokens`.
[`consistent-hash`](stages.md#consistent-hash) has the bounds.

`view.boundaries` lists further token positions at which a prompt is keyed.
With it set, a prompt usually has a key at each boundary it reaches.
The ring tries the longest key first, and the next shorter one where the load bound skips an owner.

## `consistent_hashing`

This is the preset's spec:

<!-- preset: consistent_hashing -->
```yaml
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
      - header: x-forwarded-for
        client: true
      - header: cookie
        client: true
      - header: x-smg-target-worker
        target: true
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          session_key_keeps_overloaded_owner: true
    pick: best
bindings:
  - match: { model: "*" }
    profile: consistent_hashing
```

A request with a value in `x-smg-target-worker` goes to one worker only: the worker at that position among the workers that can take the request, counted from 0.
Where the value is not a number, or is past the last such worker, the request is refused under `target-worker`.
Where no worker at all can take the request, it is placed as one that names no worker and carries no key.
A value with a byte other than a tab or printable ASCII names no worker, and its request is placed as one with no such header.

A request with no such header is placed by its `x-smg-routing-key` header.
While the binding steers, this session key keeps its overloaded owner among regular workers.
With no session key, the ring uses the client's key from `x-forwarded-for`, or `cookie` where that is absent.
If its owner is overloaded, a client key moves to the next free worker on the ring.
With neither key, every eligible worker scores the same and `best` picks one at random.

If every worker is overloaded, the ring places client and keyless requests among them.

[The request's key](policy-spec.md#the-requests-key) has the rules of each source.

## The `index` block

A model's prefix index records which worker has which prefixes.
`index` sets it for each model, by a model pattern:

```yaml
apiVersion: smg.policy/v1
index:
  "*": { kind: tree }
  "chat-*": { kind: tree, max_size: 33554432 }
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [prefix-affinity, least-load]
    pick: best
```

| Field | Meaning | Default |
|---|---|---|
| `kind` | `tree` or `hash`. | `tree` |
| `max_size` | The size bound of a tree, summed over its workers: tokens, or for text the characters plus 1024 a node. | 67108864 |
| `sweep_s` | The seconds between two sweeps, which trim the index. | 120 |
| `ttl_s` | Under `hash`, the seconds a holder lives after its last send in an SMG gateway's own map of where prompts were sent; Grand Central's own record expires no entry. | 180 |

A pattern is an exact id, `prefix*`, `*suffix` or `*`, and the most specific one wins.
A spec with a `prefix*` and a `*suffix` pattern of the same length is refused.
A `hash` entry needs at least one `view.boundaries` value.

The gateway trims each of its own trees toward `max_size` at each sweep, and a tree can grow past it between two sweeps.
Grand Central bounds its own record of sent prefixes at `max_size` divided by the block size: at the defaults, 4,194,304 entries for a model, about 230 MB.
[Index](policy-spec.md#index) has the full rules.

## Read a prefix from another worker

A request that leaves the worker holding its prefix makes its new worker compute that prefix again.
A TokenSpeed engine can read it from the holder's memory instead, when the request names the holder.
A gateway that places its own requests names it by default, under any profile.
The spec needs no word for it: a worker takes part when its engine runs with `--peer-prefix-port`.

Naming a peer moves no request.
As the gateway sends a request to its worker, it looks for the worker that holds the most of the prompt.
It names that worker when it holds at least 2048 tokens more than the request's own worker does.
A busy holder counts too, but not one whose health check fails.
Equally deep holders share the reads at random.

A draining worker takes no request and can still be read from.
So the sessions of a worker that is removed take their cached prefixes with them while it drains.
A worker drains for 5 seconds by default, which is shorter than many sessions wait between two requests.
Set an SMG gateway's `--drain-settle-secs` higher to give them time.

Two workers can read from each other when their engines state the same cache identity.
TokenSpeed engines do when they run the same model, weights and KV layout.
A pair's prefill can read from a decode worker, the only worker that caches the replies it wrote.
The workers of an `InferencePool` read from each other alone.

The gateway finds a holder by the workers' cache events.
So a worker that takes part streams its events even under a profile that reads none.
Only gRPC workers stream them.

`peer_reads` changes this for a model, in its `index` entry:

| Field | What it does | Default |
|---|---|---|
| `enabled` | `false` names no peer. | `true` |
| `min_tokens` | The fewest tokens a peer must hold past the request's own worker. | `2048` |
| `domain_label` | A worker label: only workers with the same value of it read from each other. | Unset: no label is asked for |

Set `domain_label` where some workers cannot reach others over RDMA.
A worker without the label then takes no part.

The default `min_tokens` suits a dense model, where a shorter read saves nothing.
On an idle pool, a model with a small KV cache computes a short prompt faster than it fetches one.
A higher value can suit it there, such as `8192`.

The name is advice.
If the holder has lost the prefix since, the engine computes it, and the answer is the same.
The load that Grand Central counts for the request does not change either.

Peer reads work beside `prefix-affinity`, not in its place.
Each read copies a prefix onto one more worker, where it takes the room of another.
A profile that spreads requests by load alone, or that spills early, copies far more and hits its caches less.

On a sliding-window model, a prefix that was read serves only prompts that continue it to its end.
A prompt that shares an earlier part of it is computed.
A model with full attention has no such limit.

No peer is named for these requests:

- A request that a standalone service places.
  A gateway there hears no cache events, and the service refuses `peer_reads`.

- A request to a ZMQ worker, which streams no cache events.

- A prompt that the gateway sends as text, not as token ids.

- The prompts of a batch that are left once its lookups have taken a millisecond.

`smg_peer_prefix_sources_total` and `smg_peer_prefix_source_tokens_total` count the prompts given a peer and the tokens the peers held for them.
A prompt that asks for several samples counts once.
What the engines read is in their own metrics, `tokenspeed:peer_consumed_tokens` and `tokenspeed:peer_estimation_error_tokens`.

## From the gateway's cache flags

The gateway's flags write the spec for you.
The table lists seven of them, in nine rows:

| Gateway flag | What it writes |
|---|---|
| `--policy cache_aware` | The `cache_aware` preset. |
| `--policy prefix_hash` | The `prefix_hash` preset. |
| `--policy consistent_hashing` | The `consistent_hashing` preset. |
| `--cache-index tree` or `hash` | The `kind` of the `index` block. |
| `--overlap-decay` | `decay` on `prefix-affinity`, under a `tree` index only. |
| `--selection-temperature` | `temperature` on `prefix-affinity`; the picker stays `best` with its sample. |
| `--selection-accounting-ttl-ms` | `accounting_ttl_ms` on `prefix-affinity`. |
| `--balance-uncached-credit` | `spill.uncached_credit` on `prefix-affinity`. |
| `--prefix-token-count` | `prefix_tokens` on the ring of `prefix_hash`. |

For any other flag, run the gateway with `--print-policy-spec`, and read the spec that its flags produce.

## In remote mode

In remote mode the gateway asks a standalone service for most decisions.
Under a `tree` index, that service keeps its own tree of the prompts it sent, one for each model.
It bounds each tree at `max_size` divided by the spec's `block_size`, counted in blocks.
A prompt shorter than one block is not recorded there.

A gateway there hears no cache event: with `view.block_size` unset it hashes a prompt's token ids by the size the service told it last, else by 16 tokens.
The service tells each model's size at the gateway's connect and again when the size moves, and an explicit `view.block_size` wins.
With another size no block of a prompt matches the service's index of cache events, for any stage.
When `view.block_size` is set explicitly, the service's leader writes one warning for each model whose recorded block size differs, with both sizes.

A gateway that has no token ids for a request hashes its text instead, in windows of a fixed number of bytes.
The service records such a request by its windows, and a window counts as a block.
Under the `cache_aware` preset, the service keeps using its tree for such a request once the model's index of cache events holds a block.
Such a request reads no cache event, so its holders are the workers that the tree names.
[A request hashed by its text](stages.md#a-request-hashed-by-its-text) has the rules.

Under `consistent_hashing`, a routing key keeps the worker that the gateway's own ring gives it.
Under `prefix_hash`, a prompt keeps the worker of the gateway's ring too.
So does the prompt of [a request that names its profile](policy-spec.md#a-request-that-names-its-profile), with one exception.
The service's own ring places a prompt that is named to `prefix_hash` under a binding whose own profile is `consistent_hashing`.
[Run the service](service.md) has the rest of remote mode.

## Differences from the gateway's built-in `cache_aware`

| What | The built-in policy | Grand Central |
|---|---|---|
| The random pick under `temperature` | Uses a generator of its own thread, so a decision cannot be repeated. | Uses the decision's seed, so a decision that is run again with that seed repeats its pick. |
| `--overlap-decay` under `--cache-index hash` | The policy ignores the flag. | The flag writes no `decay`, so both leave it off. |
| The record of sent prefixes | Keyed at the first block, at each doubling and at the end. | Keyed at every block, so it can find a longer match. |
