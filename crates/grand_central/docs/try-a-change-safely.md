# Try a change safely

<!-- documents: 2 -->

This page is for an operator who wants to change a live policy, and to see what the change would do before it decides every request.
Read [How a decision works](how-a-decision-works.md) first, and [the policy spec's page](policy-spec.md) for the shape of a spec.

## Four ways to try a change

| Way | Does it serve requests? | What you learn | Where it runs |
|---|---|---|---|
| A shadow | No: it is only counted. | How often the new profile would pick what the live one picked. | The gateway, and the controller. |
| A canary | Yes, a share of them. | How the new profile does on real traffic. | The gateway, and the controller. |
| An audit | No: it is only counted. | How a whole new spec's profiles agree with the running ones. | Only with a controller. |
| A dry run | No. | Whether the spec would be accepted. | The controller; a gateway without one checks its spec file only at its start. |

The *controller* is the standalone Grand Central service that gateways ask in remote mode.
A request can also name its own profile, under `override: allowed`; [the policy spec's page](policy-spec.md#a-request-that-names-its-profile) shows how.

## A shadow

A shadow is a second profile that decides requests alongside the live one, and whose decision is only counted:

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
    shadow: next
```

- Only the live profile's decision serves the request.
- The shadow sees the same workers, the same load figures and the same session pins as the live decision.
  A *session pin* records the worker of a session, and a later request of the session follows it where it can.
- It sends no request, and no [stage](how-a-decision-works.md#terms-on-this-page) learns of its pick.
- Name as a shadow a profile that no binding uses for live decisions.
  A spec whose shadow is a live profile is refused at the shadow's own path, such as `bindings[N].shadow`.
- A binding with a `pd-pair` or `epd` [plan](how-a-decision-works.md#4-the-plan-says-how-many-workers-to-pick) picks a prefill worker and a decode worker.
  There `shadow` is a map that names a profile for `prefill`, for `decode` or for both.
- Where the live profile and the shadow name the same [plugin](policy-spec.md#plugins), they share its circuit breaker.
  So the shadow's failures count on that breaker, and an open breaker bypasses the live profile's stage too.
  Neither the gateway nor the controller loads a plugin yet.

A shadow has a cost: each request waits for one more decision for every shadow that runs for it.
A spec with no shadow decides as before.

Under a standalone service, the asking gateway gives each request a time budget for its decision.
A request with less than 1 ms of it left when its decision starts skips the shadow, and that is counted as `skipped`.
The 1 ms check does not count the time that the live decision takes.
A gateway that decides in its own process sets no such budget.

### What a shadow counts

A shadow's decisions are counted under four kinds:

| Kind | Meaning |
|---|---|
| `agreed` | Both picked the same first worker, or both ended in the same outcome without a pick. |
| `other-target` | Both picked, and the first workers differ. |
| `other-outcome` | The two ended in different [outcomes](how-a-decision-works.md#the-three-outcomes): a pick, a refusal or a hold. |
| `skipped` | The shadow was due, and did not run. |

The gateway shows the counts on its metrics endpoint, as `smg_policy_shadow_decisions_total{binding,side,kind}`.
The controller shows them on its own metrics endpoint, under the same name.

`binding` is the binding's number in the spec, counted from 0.
Every binding from the sixteenth on counts under `binding="15"`.
`side` is `single` for a binding that picks one worker, and `prefill` or `decode` under a pair plan.
A fourth value of `side`, `decode-again`, counts a pair's decode worker that is chosen again after its prefill, under `plans.pd-pair.decode: after-prefill`.
The example above counts under `binding="0"` and `side="single"`.

### When a shadow is skipped

A shadow decides on the data that the live decision gathered.
That data says which workers hold the prompt in their cache only as the live profile reads it.
A shadow that would need other cache data is skipped, and counted as `skipped`:

- A shadow profile that reads which workers hold the prompt in their cache is skipped where the live profile reads no such thing.
  So the `cache_aware` [preset](presets.md)'s profile is skipped as a shadow where the live profile is the `least_load` or `random` preset's.
- The same applies where both read the cache, but the two would be given different cache data.
  For example, one gets every worker that holds the prompt and the other only as many as its `best` picker's `sample`, or both get samples of different sizes.
- A shadow profile that reads nothing of the cache chooses among all the workers, as it would live.

A `sample` does not always limit what a profile gets.
For example, it does not where the profile's `prefix-affinity` sets a `temperature` or a `decay` above zero, or an `accounting_ttl_ms` above zero under `source: merged`.
[`prefix-affinity`](stages.md#prefix-affinity) and [`best` with a sample](stages.md#best-with-a-sample) say when it does.

These are three of the cases, for a binding that picks one worker.
[A shadow profile](policy-spec.md#a-shadow-profile) has every case, and the rules of a pair's side.

## A canary

A canary is a second profile that decides a share of the binding's requests for real.
With the two profiles of the shadow example above:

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

A canary names exactly one of three ways to choose its requests:

| Form | Example | Which requests the canary decides |
|---|---|---|
| `percent` | `percent: 5` | The requests of about that many in a hundred routing keys, and about that many in a hundred of the requests with no key. From 1 to 100. |
| `tenants` | `tenants: [acme]` | The requests of those [tenants](policy-spec.md#the-tenant-and-the-priority-band). |
| `header` | `header: { name: x-canary, values: ["on"] }` | The requests that carry the header with one of its `values`, or with any text value where none is listed; list the header in [`view.headers`](policy-spec.md#the-view). |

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
- A request that names another profile under `override: allowed` is decided by that profile, and the canary decides no such request.
- Under a sessions rule, a request of a pinned session follows its pin where it can, whichever profile decides.
- A pin does not place every request: [Sessions](policy-spec.md#sessions) says what can send one elsewhere.
  One cause is the rule's `inflight_cap`, 2 by default.
  Once the pinned worker has that many of the session's requests in flight, the next one can be placed again, and the pin can move.

The canary's decision is a live one: it serves the request.
Where the spec keeps [decision records](watch-it.md#read-one-decision), a record names the profile that decided.

No series has a label for a canary.
In a gateway that decides in its own process, a request whose one worker the canary profile picked counts in `smg_worker_selection_total` under that profile's name, in the `policy` label.
So does each side of a pair that a canary profile picked.
In a gateway under a controller, a request that the controller placed counts under `policy="controller"`, and so does each side of a pair, whichever profile decided.
An encode worker counts in both under the policy that the gateway's settings give the encode side: [The selection's policy label](metrics.md#the-selections-policy-label) has every case.

### A canary and a shadow together

A binding can name both, and the shadow is due only for the requests that the canary does not decide.
Under `percent: 5` those are the requests of about 95 in a hundred routing keys, and about 95 in a hundred of the requests with no key.
A shadow that is due can still be [skipped](#when-a-shadow-is-skipped), and it then counts as `skipped`.
To compare the canary's stages on the requests it does not serve, name a copy of its profile as the shadow.
With a shadow on the binding, `percent` must stay under 100, or the spec is refused at `bindings[N].canary.percent`.

### What a canary may read

A canary profile that reads which workers hold the prompt in their cache must read the same cache data as the binding's own profile.
So the `least_load` preset's profile can be a canary where the binding's own profile is the `cache_aware` preset's, but not the other way round.

Under a `pd-pair` or `epd` plan, a canary names a profile for `prefill`, for `decode` or for both, as in `canary: { profile: { prefill: next-p, decode: next-d }, percent: 5 }`.
Under `epd`, it can also name a profile for `encode`, which picks the encode worker for each item of a request that the canary decides.

Each pair then goes to the canary as a whole, or not at all.
The gateway and the controller ask the canary at the pair's first decision only, so a decode that is chosen again after its prefill follows its pair.
After a restart or a change of leader, the controller chooses no decode again for a pair in flight: the pair keeps the decode of its first decision.
[The controller restarts](what-breaks-when-a-part-fails.md#the-controller-restarts) and [The leader changes](what-breaks-when-a-part-fails.md#the-leader-changes) say what is restored then.

[A canary profile](policy-spec.md#a-canary-profile) has the full rules.

## An audit

An audit runs a whole new spec's profiles as shadows of the running spec, and serves no request with them.
Send it to the controller with the `ApplyPolicySpec` call, in the mode `AUDIT`.
[Check and apply a spec at the controller](#check-and-apply-a-spec-at-the-controller), below, describes the call.
A *generation* is the number that a spec runs under.

- A binding is audited where its profile in the new spec is defined differently from its running one: a changed profile, an added one, or another existing one.
  The same definition under a new name is no difference.
- The controller copies that profile into the running spec under the name `audit/<name>`, as the binding's shadow, and runs the combined spec under the next generation.
- The new spec may differ from the running one only in its `generation`, in its profiles, in the profile that a binding uses, and in its `plugins` entries.
- It may add a `plugins` entry that a changed or added profile names, and leave out one that its profiles no longer name.
  An entry in both specs must be the same, or the audit is refused at `plugins.<name>`.
- An audit with any other change is refused, at the first path that differs.
- An audit in which no binding's profile differs from its running one is refused too, at `bindings`.
- A changed or added profile must be one that a binding uses for its live decisions.
  One that no binding uses so, or that a canary or a shadow names, is refused at `profiles.<name>`.
- An audit is refused where it changes the profile of a binding that already names a shadow, at `bindings[N].shadow`.
  The shadow example above is such a spec: remove its `shadow` before an audit of `current`.
- Under a `pd-pair` or `epd` plan, a binding is audited side by side.
  An `encode` profile that differs is refused, at `bindings[N].profile.encode`: the encode side has no shadow.
- Read the result in the shadow counts, under the `binding` number of the running spec's binding.
  From the sixteenth binding on, that label reads `15`, and its counts add up the shadows of every such binding.
- The counts carry no label for an audit or a generation.
  They keep what each earlier spec counted, up to the last read of the metrics endpoint while that spec ran.
- So read an audit's result as their growth from the last read before the audit to a read while it runs.
  Between two reads that are both taken while the audit runs, the growth counts the decisions between them alone.
- A series that is not there before the audit has counted nothing: read it as zero.
- The counts are each process's own: a controller counts from zero when it starts, and a new leader counts from the time it leads.
  So across a restart or a change of leader, an audit's result is the sum of each process's growth, each up to its last read.
- A gateway that refuses the combined spec keeps its own, and the audit then runs at the controller alone.

The controller reads its spec from a file (`--spec-file`), or keeps it in a folder that it writes (`--spec-store`).
Under both sources, a different `AUDIT` replaces the running one, and the same audit sent again changes nothing.
What else ends an audit depends on the source:

| Source | What ends it |
|---|---|
| `--spec-store` | An accepted `ENFORCE`, or a rollback to a generation that was not an audit. |
| `--spec-file` | A write of the file, with no `generation` line or with a number above the audit's. A restart of every controller ends it too. |

The same bytes written again, with no `generation` line, end the audit only when the controller that leads reads the file.
A standby that has read the rewritten file keeps the audit when it takes over.

A dry run of an audit is not built: `DRY_RUN` checks the spec by itself, and not as shadows of the running one.

[An audit](guarantees.md#an-audit) has the full rules.

## Check and apply a spec at the controller

The controller serves three calls for its spec on its control listener, `--control-listen`, port 30101 by default:

| Call | What it does |
|---|---|
| `ApplyPolicySpec` | Receives a spec in `yaml` or `json`, and a mode: `DRY_RUN`, `ENFORCE` or `AUDIT`. |
| `GetPolicySpec` | Returns the running spec, or an earlier generation that the controller still keeps, by its number. |
| `RollbackPolicySpec` | Runs an earlier generation again, under a new number. |

- `DRY_RUN` checks a spec and changes nothing.
- `ENFORCE` and a rollback write only under `--spec-store`.
  Under `--spec-file` they change nothing: nothing is checked, and the answer carries `read_only`, `accepted` false and no issue.
- A spec is 128 KiB at most.
- An `ENFORCE` and an `AUDIT` accept three `generation` values: none or 0, the running number, or the next one.
  Any other number is refused, older or higher.
- Under `ENFORCE`, a changed spec with none or 0 gets the next number.
  With none, 0 or the running number, a spec identical to the running one changes nothing.
- In both modes, a changed spec that writes the running number is refused.
- A rollback to the spec that already runs changes nothing.
- Where several controllers share a lease, only the one that leads serves `ApplyPolicySpec` and `RollbackPolicySpec`.
  Another one refuses them with `FAILED_PRECONDITION`, and the refusal's details name the leader it knows.
  A controller that holds the lease and has not started to lead under it answers `UNAVAILABLE`: send the call again.

There is no bundled command for these calls.
Send them with a gRPC client of your own, to the service `smg.policy.v1.GrandCentral` on the control listener.

Each call needs a caller's name: with none, it answers `UNAUTHENTICATED`.
Start the controller with `--identity-as-told control`, and send the name in the `x-smg-principal` header.
[The service's page](service.md#listeners) has the listeners' flags.

A listener named by `--identity-as-told` verifies nothing: whoever reaches it can send these calls under any name, an `ENFORCE` or a rollback among them.
The controller takes the header's value as it arrives: it must be one name, and these calls compare it with nothing.
By default the control listener binds every IPv4 address.

So use the flag only on loopback, as in `--control-listen 127.0.0.1:30101`, or behind a proxy or mesh that decides who may send these calls.
Let that proxy set the header itself, in place of the caller's value: a caller's own value is unchecked, and a call that states two names is answered `UNAUTHENTICATED`.

The request of `ApplyPolicySpec` is an `ApplyRequest`:

| Field | What it is |
|---|---|
| `document` | The spec's bytes. |
| `format` | `yaml` or `json`. |
| `mode` | `APPLY_MODE_DRY_RUN`, `APPLY_MODE_ENFORCE` or `APPLY_MODE_AUDIT`; with no mode, the call answers `INVALID_ARGUMENT`. |
| `expected_digest` | Optional. The `digest` of the spec you edited, as `GetPolicySpec` answered it. The call answers `FAILED_PRECONDITION` where another apply came first; an `ENFORCE` under `--spec-file` answers `read_only` instead. |

Its answer is an `ApplyResult`:

| Field | What it is |
|---|---|
| `accepted` | Whether the spec was accepted, or would be under a dry run. |
| `generation`, `digest` | The number the spec runs under, or would, and its `sha256:` digest; for an audit, those of the combined spec. For a spec that is not accepted, the running spec's. |
| `issues` | For a spec the check refuses, one issue: its `field_path`, its `message`, and the `plugin` it concerns, if any. |
| `needs` | For an accepted spec, the inputs its decisions read for each model, before the change and after it: prompt hashes, load reports, headers and the like. |
| `read_only` | `true` in every answer under `--spec-file`. An enforce and a rollback change nothing there. An audit that is accepted there is kept in memory only. |
| `audit_id` | Not set by any mode yet. |

A spec that the check refuses still gets an OK answer in every mode, with `accepted` false and one issue.
So read `accepted`, and not only the call's status.
`GetPolicySpec` and `RollbackPolicySpec` each name a `generation` in their request; for `GetPolicySpec`, 0 means the running spec.

[The three calls](guarantees.md#the-three-calls) has the full rules.

## In the gateway alone

A gateway without a controller reads its spec file once, at its start.
Editing the file while the gateway runs changes nothing; restart the gateway to apply it.
So in the gateway alone, try a change as a shadow or a canary first, then restart with the new profile as the live one.
[Run Grand Central inside the gateway](run-in-the-gateway.md) shows how to start a gateway with a spec of your own.
