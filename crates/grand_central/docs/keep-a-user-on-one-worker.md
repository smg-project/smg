# Keep a user on one worker

<!-- documents: 3 -->

This page is for an operator whose clients send a key, such as a session or a user id, and who wants the requests of one key on one worker.
Read [How a decision works](how-a-decision-works.md) first, and [the policy spec's page](policy-spec.md) for the shape of a spec.

## Two ways to keep a key on one worker

| Way | How it keeps the key there | Where to read |
|---|---|---|
| A sessions rule | It pins the key to a worker, and a later request of the key follows that pin where it can. | [A sessions rule](#a-sessions-rule) below. |
| A hash ring | `consistent-hash` puts the workers on a ring and prefers the worker the key falls on, then the workers after it. | [The `consistent_hashing` preset](presets.md#consistent_hashing). |

Both read the request's key, so this page explains the key first.

## The request's key

The spec lists the key sources once under `view.routing_key`.
Every binding reads its requests' keys from that list.

```yaml
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
      - rid: true
      - header: x-forwarded-for
        client: true
      - header: cookie
        client: true
    strip_lineage: true
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score: [consistent-hash]
    pick: best
bindings:
  - match: { model: "*" }
    profile: consistent_hashing
```

The sources are read in order, and the first one that has a value is the key.

| Field | Default | What it does |
|---|---|---|
| `sources` | Required | One to eight entries, plus up to four client entries and one target entry. |
| `header: NAME` | | Reads the key from that header. |
| `rid: true` | | Reads the key from the request's own id, where the request has one. |
| `max_bytes`, on an entry | 128 | The longest value the entry accepts, from 1 to 8192 bytes. |
| `client`, on an entry | `false` | The header tells one client from another, not one session. |
| `target`, on an entry | `false` | The header names a worker by a number, and gives no key. |
| `strip_lineage` | `false` | Takes the turn and retry suffixes off a key, so `conv_t2_r1` keys as `conv`. |

A value longer than `max_bytes` is passed over, and so is an empty value or one that is not UTF-8.
A source may not read a credential header, such as `authorization`, `set-cookie` or `x-api-key`.
A source's header need not be listed in `view.headers`.
If it is not listed, the engine gets only a fingerprint of the key, so no stage sees its text.

### Client entries

A client entry is read only for a request that gets no key from the other entries.
Its value places the request on a hash ring, and does nothing else.
It pins no session, and it does not exempt the request from [the overload check](policy-spec.md#overload).
`client` cannot be combined with `rid` or `max_bytes`, and a list of client entries alone is refused.

### Choosing a worker by number

A target entry names a worker by a number, as `x-smg-target-worker` does in the `consistent_hashing` preset.
The number holds a request only where its profile scores by `consistent-hash` with no `prefix_tokens`, as that preset's does.
A binding with a `canary` follows sentences of its own, on the spec's page under a target entry.
The number counts the workers that can take the request when it arrives, from 0, in the order of the request's worker list.
So while a worker ahead of it is down, the same number names another worker.

| The request | What happens |
|---|---|
| No header, or an empty one | It is placed as any other request. |
| A number that reaches a worker | Only that worker can take it. |
| A value that is no number, or a number past the last worker | It is refused, and the refusal's name is `target-worker`. |
| No worker at all can take it | It is placed as a request with no worker named and no key. |

A list of sources can have one target entry at most, and needs one plain entry with it.

## A sessions rule

A sessions rule pins a key to a worker.
The spec lists its rules by name under `sessions`, and a binding names the rule it follows.
This spec pins each `x-session-id` to the worker that first took it:

```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-session-id]
profiles:
  chat:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
sessions:
  sticky:
    sticky_header: x-session-id
bindings:
  - match: { model: "*" }
    profile: chat
    sessions: sticky
```

A pinned request still meets the profile's filters.
A request goes elsewhere when its worker is unhealthy or at the rule's cap, when a filter refuses that worker, or when a target entry names another worker.

| `sessions.<name>` field | Default | What it does |
|---|---|---|
| `sticky_header` | Required without `view.routing_key` | The header that has the key; list it in `view.headers`. |
| `headers` | The sticky header alone | The headers the key is read from, in order. The list must include the sticky header, and each name must appear once and be listed in `view.headers`. |
| `assignment` | `delegate` | How a key seen for the first time finds its worker. |
| `ttl_s` | 14400 | How many seconds an idle key stays pinned; 4294967295 means never expire. |
| `sweep_s` | 120 | How many seconds pass between sweeps of idle keys. |
| `inflight_cap` | 2 | How many requests of one key a worker has in flight before the next is placed again; 65535 means no cap. |
| `recovery` | `original` | Which of a key's two pins leads once both workers are usable again. |
| `rule_placed` | `told` | Whether the profile's stages are told of a request that the rule placed by itself. The gateway's sticky sessions use `untold`. |
| `sides` | Both sides | On a [prefill-decode pair](policy-spec.md#prefill-and-decode), the side or sides the rule covers. |
| `issue_session_id` | `false` | Whether a request with no key is given one; see below. |

With `view.routing_key`, a rule pins the key from the view and must leave out both `sticky_header` and `headers`.
Without that block, each rule names its own headers, and a binding that names no rule gives its requests no key.

### The first request of a key

| `assignment` | How the first worker is found |
|---|---|
| `delegate` | The profile decides, as for any request. |
| `random` | A random worker. |
| `min_load` | The worker with the fewest requests in flight. |
| `min_group` | The worker with the fewest active sessions. |

### The cap

At the cap, the rule tries a fresh placement.
The pin moves only to another worker below the cap.
In the gateway's own process, a key read from a header that `view.headers` does not list is not capped.

### Two pins

A key keeps two pins at most.
With `recovery: original`, a worker newly pinned for the key goes behind the pins the key has.
With `recovery: latest`, it goes ahead of them.
A pin moved at the cap goes ahead under either value.

### When a worker leaves

These rules apply under the standalone controller, which knows when a worker leaves and when it comes back.

- A worker that leaves is remembered for the longest `ttl_s` among the rules the bindings name.
  A rule that never expires counts as four hours there.
- Meanwhile its pins are not used, and the key's other pin serves where it can.
- A worker that registers again in that time as the worker it was gets back its pins.
- A different worker gets none, even under the same registration.

### When the table is full

The rule keeps its pins in a table, which is full at 4,194,304 keys.
A full table records no new key, so each request of a new key is placed with no pin and counted in `smg_policy_session_table_full_total`.
The keys already in the table keep their pins, and the table records new keys again once keys expire.

## The `manual` preset

The `manual` picker places by the binding's sessions rule:

<!-- preset: manual -->
```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-smg-routing-key]
profiles:
  manual:
    filter: [healthy, not-overloaded, not-tried]
    pick: manual
sessions:
  manual:
    sticky_header: x-smg-routing-key
    assignment: random
    ttl_s: 14400
    sweep_s: 60
    inflight_cap: 65535
bindings:
  - match: { model: "*" }
    profile: manual
    sessions: manual
```

A key seen for the first time gets a random worker, then keeps it.
A request with no key gets a random worker too, and no pin.
The profile has no scorer: a spec that names a scorer with `manual` is refused.
With `assignment: delegate`, `manual` places a new key by `min_load`.

## Give a session id to a client that has none

With `issue_session_id: true`, the issued id is one more key source for that rule's binding alone.
A request that brings no key is given one.

- The id is 32 lowercase hex digits, and it is the request's key from then on.
- It is derived from the gateway's own id of the request, so it is no secret.
- The gateway writes the id on its response, under the first of the key's headers that accepts 32 bytes.
  A sessions rule's own headers accept them.
- A request that sends the id back follows the pin.
- A client that never sends it back leaves one pin a request, which expires at `ttl_s`.
- A request that brings only a client entry's value, such as `x-forwarded-for`, is given an id too, so that value no longer chooses its worker.
  Leave `issue_session_id` out if a client's value should place such requests.
- A realtime session's set-up is given no id: the gateway sends no response that could carry one.

The gateway refuses `issue_session_id` where the id would come back under `x-request-id`, because it writes its own request id there.
A spec is refused if a binding names a rule with both `issue_session_id: true` and no expiry.

A gateway with no controller issues ids under the spec it starts with, and under an edit of its spec file that it takes.
It refuses an edit whose bindings issue ids while no binding of the spec in force issues them and that spec keeps no sample: restart the gateway for that.
The id is a key, not a credential: a client that sends another session's id joins that session.

## From the gateway's flags

The gateway writes one list of key sources for the spec.
The rings and the sticky override put the list under `view.routing_key`.
The `manual` policy names plain headers in its sessions rules when no other policy's side reads them.
Where two keyed policies need different lists, the gateway refuses the settings at its start and names both policies.

| Gateway flag | What it writes |
|---|---|
| `--policy manual` | The `manual` preset, with `sweep_s` from `--eviction-interval`: 120 by default, where the preset says 60. |
| `--policy consistent_hashing` | The `consistent_hashing` preset sets `session_key_keeps_overloaded_owner: true`. |
| `--routing-key-override`, with `manual` or `consistent_hashing` | The override adds the request's id after the headers in the view, with `strip_lineage: true`, and adds no sessions rule. |
| `--routing-key-override`, with any other policy | Sticky sessions: the key is the header or the request's own id, pinned by a sessions rule with `rule_placed: untold`. |
| `--routing-key-headers` | The headers the key is read from, in order: `x-smg-routing-key` alone by default. |
| `--routing-key-headers`, with `manual` or `consistent_hashing` | A list that leaves `x-smg-routing-key` out gets it added at the end. With `--routing-key-override` as well, the gateway refuses such a list when it starts. |
| `--routing-key-headers`, with `prefix_hash` | The key is read from the list as written. With `--routing-key-override`, the request's own id follows the list. |
| `--routing-key-headers`, with any other policy | Nothing without `--routing-key-override`. With it, the key is read from the list as written, then from the request's own id. |

While the binding steers, a session key from a header or `rid` can [keep its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto).
The bare ring in [the request's key](#the-requests-key) uses the same v1 default as the preset.

To see what your own flags write, run the gateway with `--print-policy-spec`.

## Limits

- At the controller, decisions made at the same moment for one key all read its count before any is recorded, so a burst can pass the cap.
- On a prefill-decode pair, each side follows its own pin.
- A sessions rule does not place the media items that an encode worker takes.
