# Presets

A *preset* is a complete policy spec under a name.
This page shows the spec each preset builds and where it reads a request's key.

[The built-in stages](stages.md) has the stages' rules and parameters.
[The policy spec's page](policy-spec.md) has a spec's fields outside its stages.

## What a preset holds

`PolicySpec::preset("least_load")` builds a complete spec with generation 1.
A name the crate does not hold is refused.

- Each preset has one profile, under the preset's own name.

- Each profile starts with the same three filters: `healthy`, `not-overloaded` and `not-tried`.

- Where those filters leave no worker, a fallback can still place the request: [When no worker is left](guarantees.md#when-no-worker-is-left) has the rules.

- One binding sends every request that takes one worker to that profile, whatever its model.

- The specs below leave the `generation` line out.

| Preset | Scorers | Picker |
|---|---|---|
| [`random`](#random) | None | `random` |
| [`round_robin`](#round_robin) | None | `round-robin` |
| [`passthrough`](#passthrough) | None | `passthrough` |
| [`power_of_two`](#power_of_two) | `least-load` | `power-of-two` |
| [`least_load`](#least_load) | `least-load` | `best` |
| [`consistent_hashing`](#consistent_hashing) | `consistent-hash` | `best` |
| [`prefix_hash`](#prefix_hash) | `consistent-hash`, `least-requests` | `best` |
| [`manual`](#manual) | None | `manual` |
| [`cache_aware`](#cache_aware) | `warmup-slice`, `prefix-affinity`, `kv-pressure`, `least-load` | `best` |
| [`bucket`](#bucket) | `bucket` | `best` |

The [preset constructors](../src/document/spec/presets.rs) build them.

## Presets built in code

### The forms of `power_of_two`

`PolicySpec::power_of_two` takes a load metric and builds the preset in one of four forms.

| Metric | Scorer | Picker |
|---|---|---|
| `ExpectedWait` | `least-load` | `power-of-two` |
| `Requests` | `least-load` | `power-of-two-count-first` |
| `LeastRequests` | `least-load` | `count-first` |
| `ResidentTokens` | `resident-work` | `best` |

- `ExpectedWait` is the preset under its bare name.

- `ResidentTokens { request_tokens }` hands its number to `resident-work` as the stage's `request_tokens`.

- The last two forms draw no two workers: each compares every worker the filters keep.

### A pair, and a pair with an encode side

`PolicySpec::pair_presets(prefill, decode)` builds a spec for a prefill and decode pair from two preset names.
`PolicySpec::epd_presets(encode, prefill, decode)` adds an encode side.

- The profiles are named `prefill` and `decode`, and the third `encode`.

- The prefill profile gains the filter `has-capacity`, and the decode profile gains `has-room`.
  Each stands behind `not-overloaded`.

- The plan is `pd-pair`, or `epd` with an encode side.

- The binding is built anew and names no sessions rule.
  The view takes `routing_key` from the prefill or decode preset with more sources.
  It omits the block where neither preset names sources for the view.

- [The host's two bits](stages.md#the-hosts-two-bits) says what the two filters read.
  [Plans](policy-spec.md#plans) says how a pair is picked.

## Each preset's spec

The ring presets and `manual` list their sources under `view.routing_key`.
The host resolves a key from them and supplies it: a header in a `DecideRequest` alone creates no key.
[Keys and compare profiles](embedding.md#keys-and-compare-profiles-a-hosts-calls) has the calls.

### `random`

The picker draws among the workers that pass the filters.
The profile names no scorer.

<!-- preset: random -->
```yaml
apiVersion: smg.policy/v1
profiles:
  random:
    filter: [healthy, not-overloaded, not-tried]
    pick: random
bindings:
  - match: { model: "*" }
    profile: random
```

### `round_robin`

The picker rotates through a worker list, or through a set of survivors.
[`round-robin`](stages.md#round-robin) has the rule.

- A retry takes no turn of its list.
  It rotates among the workers it is left.

- As a rule another set of survivors turns a rotation of its own.

- The picker keeps a bounded table of rotations.
  A set whose place another set took starts again at a drawn worker.

<!-- preset: round_robin -->
```yaml
apiVersion: smg.policy/v1
profiles:
  round_robin:
    filter: [healthy, not-overloaded, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*" }
    profile: round_robin
```

### `passthrough`

The picker takes the first survivor in the host's order.

<!-- preset: passthrough -->
```yaml
apiVersion: smg.policy/v1
profiles:
  passthrough:
    filter: [healthy, not-overloaded, not-tried]
    pick: passthrough
bindings:
  - match: { model: "*" }
    profile: passthrough
```

### `power_of_two`

The picker compares the estimated waits of two random draws.
A draw that meets refused workers can leave the pick to a pass over the whole pool.

<!-- preset: power_of_two -->
```yaml
apiVersion: smg.policy/v1
profiles:
  power_of_two:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: power-of-two
bindings:
  - match: { model: "*" }
    profile: power_of_two
```

### `least_load`

The one scorer favors the shortest estimated wait, and `best` picks by that score.
[`least-load`](stages.md#least-load) says how the wait is estimated.

<!-- preset: least_load -->
```yaml
apiVersion: smg.policy/v1
profiles:
  least_load:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: least_load
```

### `consistent_hashing`

The scorer favors the key's owner on a hash ring, then the ring's next members.

- The view names four sources.
  [The request's key](policy-spec.md#the-requests-key) has the rules for each kind.

- The last source names a worker by a number, under `x-smg-target-worker`.
  The next three items are for a request that names none.

- The key's source is the header `x-smg-routing-key`.
  While the binding steers among regular workers, this session key keeps its owner even when the worker reaches an overload threshold.

- With no such key the scorer takes the client's key.
  That key's source is `x-forwarded-for`, or `cookie` where the request carries no `x-forwarded-for`.

- With neither key the scorer gives the same score to every worker it scores, and `best` draws among them.

- A binding can name a sessions rule to pin the key of `x-smg-routing-key`.
  It pins no client's key.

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

### `prefix_hash`

The ring places a request by its routing key, or by its prompt's prefix where it has none.

- The view names one key source, the header `x-smg-routing-key`.

- A request with no such key is keyed by its prompt's prefix.
  The spec shown states no `view.boundaries`, so the depth is the stage's `prefix_tokens`: 256 tokens.

- The key folds the prompt's block hashes through its last whole block within that depth.
  A prompt with no whole block that shallow has no key.

- On a ring the request's caller lends, the prefix is the prompt's first tokens to that depth, and no block is rounded off.
  A text counts four characters a token.

- Under `view.boundaries` a prompt as a rule has a key at each boundary it reaches.
  The ring tries the deepest first, and the next one down where the bound passes an owner over.
  A prompt that reaches none falls to `prefix_tokens`.

- A prompt reaches a boundary on the crate's own ring by holding the boundary's last whole block, and on a lent ring by its tokens.

- As a rule two prompts that differ anywhere in that prefix take different keys, so they spread over the workers.

- A load bound can pass the key's owner over: [`consistent-hash`](stages.md#consistent-hash) has its two parameters.

- `least-requests` places a request when no key can be used.
  A prefix ring cannot set [`session_key_keeps_overloaded_owner`](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto) to `true`.

- A binding can name a sessions rule to pin the key of `x-smg-routing-key`.
  It pins no prefix's key.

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

### `manual`

The picker `manual` places by the binding's sessions rule: its assignment and its pins.
The rule can pin the key that the host resolves from the header `x-smg-routing-key`.
The profile names no scorer.

- As a rule a key seen for the first time takes a random worker.
  So does a request with no key, which takes no pin.

- Where the filters leave no worker, a fallback can place the request with no pin: [When no worker is left](guarantees.md#when-no-worker-is-left) has it.

- The rule sweeps idle keys every 60 seconds.

- An `inflight_cap` of 65535 means no cap.

- [Sessions](policy-spec.md#sessions) has each field's rule.

<!-- preset: manual -->
```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-smg-routing-key]
  routing_key:
    sources:
      - header: x-smg-routing-key
profiles:
  manual:
    filter: [healthy, not-overloaded, not-tried]
    pick: manual
sessions:
  manual:
    assignment: random
    ttl_s: 14400
    sweep_s: 60
    inflight_cap: 65535
bindings:
  - match: { model: "*" }
    profile: manual
    sessions: manual
```

### `cache_aware`

Four scorers blend cache warm-up, prefix reuse and least load.
The picker is `best` with a sample of 16.

- The bare `kv-pressure` leaves its gate off: [`kv-pressure`](stages.md#kv-pressure) has the two limits.

- The prefix stage names no `source`, so it reads `merged`.
  [`prefix-affinity`](stages.md#prefix-affinity) has the three values.

- [`warmup-slice`](stages.md#warmup-slice) says which workers a request warms, and when it warms none.

- [`best` with a sample](stages.md#best-with-a-sample) says when the picker draws its sample.

- [The record of sent prefixes](embedding.md#the-record-of-sent-prefixes) says what the engine records for a profile that reads sent prefixes.

- The stock controller can ask a gRPC engine for its cache events: [Cargo features](embedding.md#cargo-features) says through which row.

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

### `bucket`

The scorer groups prefill prompts by size.
The standalone controller serves this preset.

<!-- preset: bucket -->
```yaml
apiVersion: smg.policy/v1
profiles:
  bucket:
    filter: [healthy, not-overloaded, not-tried]
    score: [bucket]
    pick: best
bindings:
  - match: { model: "*" }
    profile: bucket
```
