# Try a change safely

<!-- documents: 2 -->

This page is for an operator who wants to change a live policy, and to see what the change would do before it decides every request.
Read [How a decision works](how-a-decision-works.md) first, and [the policy spec's page](policy-spec.md) for the shape of a spec.

## Five ways to try a change

| Way | Does it serve requests? | What you learn | Where it runs |
|---|---|---|---|
| A compare profile | No: it is only counted. | How often the new profile would pick what the live one picked. | The gateway, and the controller. |
| A canary | Yes, a share of them. | How the new profile does on real traffic. | The gateway, and the controller. |
| An audit | No: it is only counted. | How a whole new spec's profiles agree with the running ones. | Only with a controller. |
| A shadow | No: a second set of workers gets copies, and their answers are thrown away. | How another engine version, other flags or other hardware do on the same requests, by those workers' own metrics. | Only the gateway, over HTTP or gRPC (`/generate`), with no controller: [A shadow](policy-spec.md#a-shadow). |
| A dry run | No. | Whether the spec would be accepted. | At the controller with [`DRY_RUN`](#check-and-apply-a-spec-at-the-controller), or in the gateway alone with [`--check-policy-spec`](#in-the-gateway-alone). |

The *controller* is the standalone Grand Central service that gateways ask in remote mode.
A request can also name its own profile, under `override: allowed`; [the policy spec's page](policy-spec.md#a-request-that-names-its-profile) shows how.

## A compare profile

A compare profile is a second profile that decides requests alongside the live one.
Its decision is only counted, to compare the two:

```yaml
apiVersion: smg.policy/v1
profiles:
  current:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  next:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-requests]
    pick: best
bindings:
  - match: { model: "*" }
    profile: current
    compare: next
```

- Only the live profile's decision serves the request.
- The compare profile sees the same workers, the same load figures and the same session pins as the live decision.
  A *session pin* records the worker of a session, and a later request of the session follows it where it can.
- It sends no request, and no [stage](how-a-decision-works.md#terms-on-this-page) learns of its pick.
- `compare` takes a profile that no binding uses for live decisions.
  A spec that names a live profile there is refused at that path, such as `bindings[N].compare`.
- A binding with a `pd-pair` or `epd` [plan](how-a-decision-works.md#4-the-plan-says-how-many-workers-to-pick) picks a prefill worker and a decode worker.
  There `compare` is a map that names a profile for `prefill`, for `decode` or for both.
- Where the live profile and the compare profile name the same [plugin](policy-spec.md#plugins), they share its circuit breaker.
  So the compare profile's failures count on that breaker, and an open breaker bypasses the live profile's stage too.
  Neither the gateway nor the controller loads a plugin yet.

A compare profile has a cost: each request waits for one more decision for every one that runs for it.
A spec with no compare profile decides as before.

Under a standalone service, the asking gateway gives each request a time budget for its decision.
A request with less than 1 ms of it left when its decision starts skips the compare profile, and that is counted as `skipped`.
The 1 ms check does not count the time that the live decision takes.
A gateway that decides in its own process sets no such budget.

### What a compare profile counts

A compare profile's decisions are counted under four kinds:

| Kind | Meaning |
|---|---|
| `agreed` | Both picked the same first worker, or both ended in the same outcome without a pick. |
| `other-target` | Both picked, and the first workers differ. |
| `other-outcome` | The two ended in different [outcomes](how-a-decision-works.md#the-three-outcomes): a pick, a refusal or a hold. |
| `skipped` | The compare profile was due, and did not run. |

The gateway shows the counts on its metrics endpoint, as `smg_policy_compare_decisions_total{binding,side,kind}`.
The controller shows them on its own metrics endpoint, under the same name.

`binding` is the binding's number in the spec, counted from 0.
Every binding from the sixteenth on counts under `binding="15"`.
`side` is `single` for a binding that picks one worker, and `prefill` or `decode` under a pair plan.
A fourth value of `side`, `decode-again`, counts a pair's decode worker that is chosen again after its prefill, under `plans.pd-pair.decode: after-prefill`.
The example above counts under `binding="0"` and `side="single"`.

### When a compare profile is skipped

A compare profile decides on the data that the live decision gathered.
That data says which workers hold the prompt in their cache only as the live profile reads it.
A compare profile that would need other cache data is skipped, and counted as `skipped`:

- The `cache_aware` [preset](presets.md) needs a list of workers that hold the prompt.
  As a compare profile behind `least_load` or `random`, it is skipped because neither live profile gets that list.
- The same applies where both read the cache, but the two would be given different cache data.
  For example, one gets every worker that holds the prompt and the other only as many as its `best` picker's `sample`, or both get samples of different sizes.
- A compare profile that reads nothing of the cache chooses among all the workers, as it would live.

A `sample` does not always limit what a profile gets.
For example, it does not where the profile's `prefix-affinity` sets a `temperature` or a `decay` above zero, or an `accounting_ttl_ms` above zero under `source: merged`.
[`prefix-affinity`](stages.md#prefix-affinity) and [`best` with a sample](stages.md#best-with-a-sample) say when it does.

These are three of the cases, for a binding that picks one worker.
[A compare profile](policy-spec.md#a-compare-profile) has every case, and the rules of a pair's side.

## A canary

A canary is a second profile that decides a share of the binding's requests for real.
With the two profiles of the example above:

```yaml
apiVersion: smg.policy/v1
profiles:
  current:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  next:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-requests]
    pick: best
bindings:
  - match: { model: "*" }
    profile: current
    canary: { profile: next, percent: 5 }
```

Choose exactly one of these forms in place of `percent: 5` above.
For `tenants` or `header`, use the same gateway tenant key or header name in the canary and the top-level declaration.

| Form | Example | Which requests the canary decides |
|---|---|---|
| `percent` | `percent: 5` | The requests of about that many in a hundred routing keys, and about that many in a hundred of the requests with no key. From 1 to 100. |
| `tenants` | `tenants: ["auth:acme"]` | Requests from the listed [tenants](policy-spec.md#the-tenant-and-the-priority-band). For `acme` using a tenant API key, set `tenants: { "auth:acme": {} }` at the top level. |
| `header` | `header: { name: x-canary, values: ["on"] }` | Requests with a listed header value, or any text value if none is listed. Include the header in [the view](policy-spec.md#the-view) with `view: { headers: [x-canary] }`. |

Under a controller, a gateway sends each listed header by its position in the `view.headers` of the spec that it runs.
So until a gateway runs the controller's spec, a `header` canary can read another header there, or none.

### How `percent` chooses

- `percent` is a share of the binding's [routing keys](how-a-decision-works.md#terms-on-this-page), and of its requests that carry no key.
- A request with a routing key is chosen by its key, so a session stays with one profile on every gateway while the share stays the same.
- A request with no key is chosen at random, again at each decision.
- Raising the share only moves keys to the canary, and lowering it only moves keys back.

### What a canary does not change

- The binding's [sessions rule](policy-spec.md#sessions), its pins and its [`overload` block](policy-spec.md#overload) apply to both profiles.
  So does the spec's [`view.routing_key`](policy-spec.md#the-requests-key).
- Under `override: allowed`, a request that names another profile bypasses the canary.
  The named profile decides the request if the binding allows it, and the request is declined otherwise.
- Under a sessions rule, a request of a pinned session follows its pin where it can, whichever profile decides.
- A pin does not place every request: [Sessions](policy-spec.md#sessions) says what can send one elsewhere.
  One cause is the rule's `inflight_cap`, 2 by default.
  Once the pinned worker has that many of the session's requests in flight, the next one can be placed again, and the pin can move.

### Which profile decided

For a single worker, a [decision record](watch-it.md#read-one-decision) from the current generation names the profile that picked it.
On a successful pair pick, `trace.profile` identifies the prefill profile, so it cannot tell you whether a canary for `decode` alone ran.
If every decode attempt after a prefill pick fails, the refusal keeps the last decode attempt's trace.

When `trace.no_profile` is false, `trace.profile` gives the profile's position in that generation of the spec, counting from 0 in name order.
The table shows which profile that number identifies when a canary replaces `prefill` with `next-p`, `decode` with `next-d`, or both.

| Pair decision | No canary | Prefill only | Decode only | Both sides |
|---|---|---|---|---|
| Pair picked | `prefill` | `next-p` | `prefill` | `next-p` |
| Prefill profile finds no worker | `prefill` | `next-p` | `prefill` | `next-p` |
| All decode attempts refused after a prefill pick | `decode` | `decode` | `next-d` | `next-d` |

For a pair, `profile_name` is empty when the binding names the traced profile only in its `canary`.
Here that happens wherever the table shows `next-p` or `next-d`.

No series has a label for a canary.
In a gateway that decides in its own process, a request whose one worker the canary profile picked counts in `smg_worker_selection_total` under that profile's name, in the `policy` label.
So does each side of a pair that a canary profile picked.
In a gateway under a controller, a request that the controller placed counts under `policy="controller"`, and so does each side of a pair, whichever profile decided.
An encode worker counts in both under the policy that the gateway's settings give the encode side: [The selection's policy label](metrics.md#the-selections-policy-label) has every case.

### A canary and a compare profile together

A binding can name both, and the compare profile is due only for the requests that the canary does not decide.
With `percent: 5`, the compare profile sees requests from about 95 in a hundred routing keys and about 95 in a hundred requests without a key.
An override that selects another profile bypasses the draw, so the compare profile is due for that request too.
A compare profile that is due can still be [skipped](#when-a-compare-profile-is-skipped), and it then counts as `skipped`.

To compare the canary's stages on the requests it does not serve, name a copy of its profile as the compare profile.
With a compare profile on the binding, `percent` must stay under 100, or the spec is refused at `bindings[N].canary.percent`.

### What a canary may read

If both profiles read which workers hold the prompt, they must read the same cache data.
On a `single` binding, the canary can also get its own list of those workers when the live profile reads none.
Here is what the validator accepts for two [presets](presets.md) on one binding that matches every model.

| Live profile | Canary profile | No compare profile | With a `round_robin` compare profile |
|---|---|---|---|
| `cache_aware` | `least_load` | Yes | Yes |
| `least_load` | `cache_aware` | Yes | No |

The `cache_aware` canary behind `least_load` needs its own list.
The validator refuses that combination with any compare profile on the binding or in a spec that [matches on a fact of the request](policy-spec.md#what-a-match-on-the-request-changes).

Under a `pd-pair` or `epd` plan, a canary names a profile for `prefill`, for `decode` or for both, as in `canary: { profile: { prefill: next-p, decode: next-d }, percent: 5 }`.
Under `epd`, it can also name a profile for `encode`, which picks the encode worker for each item of a request that the canary decides.

Each pair then goes to the canary as a whole, or not at all.
The gateway and the controller ask the canary at the pair's first decision only, so a decode that is chosen again after its prefill follows its pair.
After a restart or a change of leader, the controller chooses no decode again for a pair in flight: the pair keeps the decode of its first decision.
[The controller restarts](what-breaks-when-a-part-fails.md#the-controller-restarts) and [The leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) say what is restored then.

[A canary profile](policy-spec.md#a-canary-profile) has the full rules.

## An audit

The controller no longer serves `APPLY_MODE_AUDIT`: calling `ApplyPolicySpec` with `AUDIT` returns `UNIMPLEMENTED`.
Use an explicit [compare profile](policy-spec.md#a-compare-profile) in `--spec-file` instead to compare a candidate profile against live decisions.

[An audit](guarantees.md#an-audit) keeps the wire compatibility note.

## Check and apply a spec at the controller

The controller serves spec reads and dry-run previews on its control listener, `--control-listen`, port 30101 by default:

| Call | What it does |
|---|---|
| `ApplyPolicySpec` | Receives a spec in `yaml` or `json` with `APPLY_MODE_DRY_RUN`; `ENFORCE` and `AUDIT` return `UNIMPLEMENTED`. |
| `GetPolicySpec` | Returns the running spec, or an earlier generation that the controller still keeps, by its number. |
| `RollbackPolicySpec` | Kept for wire compatibility; returns `UNIMPLEMENTED`. |

- `DRY_RUN` checks a spec and changes nothing.
- Edit `--spec-file` to apply or roll back a change; `ENFORCE`, `AUDIT` and `RollbackPolicySpec` return `UNIMPLEMENTED`.
- A spec is 128 KiB at most.
- Where several controllers share a lease, only the leader serves `ApplyPolicySpec` in `DRY_RUN` mode.
  A standby refuses it with `FAILED_PRECONDITION`, naming the leader it knows.
  A controller holding the lease before leading answers `UNAVAILABLE`: send the call again.
- The controller requires `--spec-file` and refuses `--spec-store`; even the leader returns `UNIMPLEMENTED` for `ENFORCE`, `AUDIT` and `RollbackPolicySpec`.

Use `smg spec get` and `smg spec apply <file> --dry-run` on the control listener ([Change the spec](run-as-a-service.md#5-change-the-spec)), or a gRPC client against `smg.policy.v1.GrandCentral`.

Each call needs a caller's name: with none, it answers `UNAUTHENTICATED`.
Configure `--control-client-ca` on the controller so callers authenticate with a verified client certificate (`METHOD_MTLS`), or include `control` in `--identity-as-told` and send the name in `x-smg-principal`.
[The service's page](service.md#tls-and-identity) has the listeners' TLS and identity flags.

A listener named by `--identity-as-told` verifies nothing: whoever reaches it can send control calls under any name.
The controller takes the header's value as it arrives: it must be one name, and these calls compare it with nothing.
By default the control listener binds every IPv4 address.

So use the flag only on loopback, as in `--control-listen 127.0.0.1:30101`, or behind a proxy or mesh that decides who may send these calls.
Let that proxy set the header itself, in place of the caller's value: a caller's own value is unchecked, and a call that states two names is answered `UNAUTHENTICATED`.

The request of `ApplyPolicySpec` is an `ApplyRequest`:

| Field | What it is |
|---|---|
| `document` | The spec's bytes. |
| `format` | `yaml` or `json`. |
| `mode` | `APPLY_MODE_DRY_RUN` only; `ENFORCE` and `AUDIT` answer `UNIMPLEMENTED`, and no mode answers `INVALID_ARGUMENT`. |
| `expected_digest` | Optional. The `digest` of the spec you edited, as `GetPolicySpec` answered it. Answers `FAILED_PRECONDITION` when another generation stands. |

Its answer is an `ApplyResult`:

| Field | What it is |
|---|---|
| `accepted` | Whether the spec would be accepted under a dry run. |
| `generation`, `digest` | The number the spec would run under and its `sha256:` digest, or the running spec's when not accepted. |
| `issues` | For a spec the check refuses, one issue: its `field_path`, its `message`, and the `plugin` it concerns, if any. |
| `needs` | For an accepted spec, the inputs its decisions read for each model, before the change and after it: prompt hashes, load reports, headers and the like. |
| `read_only` | Always `true`: the controller accepts spec changes through `--spec-file` only. |
| `audit_id` | Not set. |

A spec that the check refuses still gets an OK answer in `DRY_RUN` mode, with `accepted` false and one issue.
So read `accepted`, and not only the call's status.
For `GetPolicySpec`, `generation` 0 means the running spec.

[The three calls](guarantees.md#the-three-calls) has the full rules.

## In the gateway alone

A gateway without a controller watches its `--policy-spec` file and applies accepted edits without a restart.
An edit usually takes effect about a second after the last write.
The gateway also checks the file every 30 seconds in case the file system sends no notice.
If the gateway refuses an edit, it logs a warning and keeps the running spec.
[Some settings require a restart](run-in-the-gateway.md#edit-the-file-while-the-gateway-runs) even if the file passes the startup checks.

1. Add a compare profile or a canary to a copy of the file.
2. Add `--check-policy-spec` to the gateway's [usual start command](run-in-the-gateway.md#check-the-file-before-a-start), point `--policy-spec` at the copy and run the command.
   This checks the copy as a start would and exits without starting the gateway.
3. If the check passes and the change needs no restart, replace the live file with the checked copy.
   Look for `an edit of the policy spec file is in force` in the gateway log.
4. Once the counts look right, repeat the check and replacement with the new profile as the live one.
