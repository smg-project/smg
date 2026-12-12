# Write a policy spec

<!-- documents: 2 -->

This page is for an operator who writes a policy spec by hand, or edits one the gateway printed.
It covers the shape of the file, how bindings choose a profile for each request, and how to check a spec before it runs.
A *binding* is the spec's rule that says which requests use which *profile*, and a profile is one way to choose a worker.
Read [How a decision works](how-a-decision-works.md) first: it explains both, and a profile's stages, which are filters, scorers and pickers.

## A worked example

This spec sends long chat prompts to one profile and short ones to another:

```yaml
apiVersion: smg.policy/v1
profiles:
  long:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  short:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "chat-*", prompt_tokens: { min: 4096 } }
    profile: long
  - match: { model: "chat-*" }
    profile: short
```

Here is what it does with four requests:

| Request | First binding that matches | Profile |
|---|---|---|
| `chat-small`, prompt of 5,000 tokens | The first | `long` |
| `chat-small`, prompt of exactly 4,096 tokens | The first: both bounds are inclusive | `long` |
| `chat-small`, prompt of 300 tokens | The second | `short` |
| `embed-1`, any prompt | None | Refused |

Grand Central reads the bindings in order, and the first one that matches on every field decides.
A later binding is not read, so put the narrow bindings first and the wide ones last.
A request that no binding matches is refused.
End with a binding of `model: "*"` if every model should be served.

A refusal reaches the client as an HTTP status and a code, and the decision carries a name for what refused it.
For `embed-1` here the status is 501, the code is `no_policy_plan_for_model` and the name is `binding`.
The request's decision record, where the spec's `explain` keeps one, shows the name as `decision.shed.emptied_by`: read it at `/policy/explain/{id}`.
[How a decision works](how-a-decision-works.md#the-three-outcomes) lists the statuses, the codes and the names.

## The shape of a spec

A spec is one YAML or JSON file.
These are its fields:

| Field | What it holds | Default |
|---|---|---|
| `apiVersion` | Always `smg.policy/v1`. | Required |
| `generation` | The spec's number; 0 asks the controller, the standalone Grand Central service, to number it. | `0` |
| `profiles` | The profiles, by name; at least one. | Required |
| `sessions` | Sticky rules by name. A binding can name one to keep requests of a key on one worker. | Empty |
| `bindings` | The bindings, in order. | Empty |
| `view` | What a decision may read, such as request headers and worker labels. | Each field's own default |
| `explain` | `sample: N` keeps every Nth decision for `/policy/explain`. | `0`: none |
| `plans` | Settings for a request that two workers serve as a pair: a prefill worker reads the prompt, and a decode worker writes the answer. | Each field's own default |
| `index` | Settings, by model, of the prefix index: the record of which workers hold which prompt prefixes. | Empty |
| `signals` | Extra named values of a worker's load report, for stages to read. | Empty |
| `plugins` | The plugins the profiles name: stages that run as a WebAssembly component or a gRPC service, each loaded by the program that runs the spec. | Empty |
| `admissions` | Named blocks that a binding can point to: each queues low-priority requests while workers are busy, limits request rates, or both. | Empty |
| `tenants` | The ids that bindings and canaries can name, with an optional highest priority band for each. | Empty |

[The policy spec's page](policy-spec.md) has each field's rules.

A few rules of the format:

- YAML and JSON use the same types.
- In YAML, quote a string that looks like a number, a boolean or a null.
- A key with no value is null: write `[]` or `{}` for an empty list or map.
- The crate's [JSON schema](../policyspec.schema.json) describes the file, but it does not cover every rule.
  A spec the schema accepts can still be refused.

## Profiles

A profile names its filters, its scorers and one picker.
Write a stage as a bare name, or as a name with its settings:

```text
score:
  - least-load: { weight: 3 }
  - least-requests
```

`pick` is required; `filter` and `score` may be empty.
[How a decision works](how-a-decision-works.md#5-the-profile-filters-scores-and-picks) lists the five built-in filters.
These scorers and pickers are enough for a first spec:

| Stage | Kind | What it does |
|---|---|---|
| `least-load` | Scorer | Favors the shortest estimated wait. |
| `least-requests` | Scorer | Favors the fewest requests in flight. |
| `consistent-hash` | Scorer | Favors the worker that owns the request's routing key: a value of the request, such as a header's. |
| `best` | Picker | Takes the highest score. |
| `round-robin` | Picker | Takes the workers in turn. |
| `random` | Picker | Draws a worker. |

[The stages page](stages.md) lists every stage with its settings.

A profile's name is any text of one character or more.
Names that begin with `audit/` are reserved, so write no such name.
The controller writes them itself when it runs a new spec as an audit: a trial next to the running spec that serves no request.
The controller refuses a spec that writes one, and so does a gateway that reads its own spec file.

## Bindings

A binding's `match` block has the fields below.
A request must meet every field in the block.

| Field | What it matches | Default |
|---|---|---|
| `match.model` | An exact id, `prefix*`, `*suffix` or `*`. | `*` |
| `match.prompt_tokens` | A prompt size from `min` to `max`; write one bound or both. | Every size |
| `match.uncached_tokens` | An estimate of the request's uncached tokens from `min` to `max`; write one bound or both. A controller takes it on a `single` binding whose `override` is `locked`: [its rules](policy-spec.md#the-estimated-uncached-tokens). | Every request |
| `match.header` | A header's `name`, and the `values` that match. | Every request |
| `match.tenant` | One tenant id: the gateway's name for a caller, as [By tenant and priority](#by-tenant-and-priority) lists. | Every request |
| `match.priority` | A priority band from `min` to `max`: the request's class as a number, as [By tenant and priority](#by-tenant-and-priority) says. | Every band |

A single request passes over a binding of `pd-pair` or `epd`.
A spec with one profile and no bindings sends every request that one worker answers alone to that profile, whatever its model.
A spec with more than one profile and no bindings is refused.
A binding's *plan* says how many workers one decision picks: [`single`, the default, `pd-pair` or `epd`](how-a-decision-works.md#4-the-plan-says-how-many-workers-to-pick).
It is not the spec's `plans` field, which holds a pair's settings.

### By prompt size

A bound left out is open: `{ min: 4096 }` has no upper bound.
The size is the request's count of token ids.
A request of text alone is sized at its text's bytes divided by four, rounded down.
A request with no prompt has size 0.
A spec that matches on size makes the gateway work out the size of every request's prompt.

### By a header

List the header under `view.headers` first, then match on it:

```yaml
apiVersion: smg.policy/v1
view:
  headers: [x-tier]
profiles:
  reserved:
    filter: [healthy, not-tried]
    pick: round-robin
  shared:
    filter: [healthy, not-tried]
    pick: round-robin
bindings:
  - match: { model: "*", header: { name: x-tier, values: [gold, silver] } }
    profile: reserved
  - match: { model: "*" }
    profile: shared
```

With `values`, the header must equal one of them byte for byte; without `values`, the header only has to be present.
A header with an empty value counts as present.
Where a request sends the header twice, the first one is read.
`view.headers` may not list credential headers, such as `authorization`, `cookie` or `x-api-key`.

### By tenant and priority

The gateway names each caller's tenant in one of four forms:

| Form | The caller |
|---|---|
| `auth:<id>` | A caller with a tenant's API key (`--tenant-api-key`): that tenant's id. A caller with the gateway's shared API key (`--api-key`): that key's SHA-256, in hex. |
| `header:<value>` | The value of the tenant header, `x-smg-tenant-id` by default, where the gateway runs with `--trust-tenant-header`. |
| `ip:<address>` | A caller known by its address alone. |
| `anonymous` | A caller the gateway knows nothing of. |

Write `match.tenant` in one of these forms and list the id under `tenants`.
A gateway refuses any other, and a `header:` form while it does not trust the tenant header.

A request's priority band comes from the class that its `x-smg-priority` header names.
The gateway first caps that class at the tenant's highest allowed class.
That cap is a setting of the priority scheduler, the gateway's own queue by class.

A tenant listed under `tenant_policies` in the file that `--priority-scheduler-config` names has the `max_class` written there.
Every other tenant has the class of `--priority-scheduler-default-max-class`, which is `default` unless you set it.
The gateway reads both with the scheduler on or off.
So by default no request is above the class `default`, which is band 0, and a match above band 0 matches no request until you raise a cap.

| Class | Band |
|---|---|
| `bulk` | -100 |
| `default` | 0 |
| `interactive` | 100 |
| `system` | 200 |

With the cap raised to `system`, `priority: { min: 100 }` matches the interactive and the system class.
A request with no tenant matches no `match.tenant`, and a request with no band is in band 0.

### By worker labels

List `labels` on the binding to hold its requests to workers that carry every label.
A worker's *labels* are the `key=value` pairs that it registers with: at a gateway, the body of a `POST /workers` call carries them, as in `"labels": {"tier": "gold"}`.
At a controller, a `RegisterWorker` call or discovery registers a worker with its labels.
List each label under `view.labels` too, as `key` or `key=value`.
Where no worker carries the labels, the request is refused: the gateway answers 503, and the refusal's name is `binding-labels`.

## Let a request choose its profile

A binding's `override` field sets whether a request may name its profile:

| `override` | What it does |
|---|---|
| `locked` (the default) | The binding's profile decides every request, and a name is ignored. |
| `allowed` | A request that names a profile of the spec in the `x-smg-policy-profile` header is decided by that profile. |

The named profile replaces the binding's profile; the binding's other fields stay.
It also drops the binding's canary, a second profile that decides a share of the binding's requests.
A name the binding cannot use is refused: the gateway answers 400 `unknown_policy_profile`.
This is not the gateway's `--routing-key-override` flag.
That flag turns on sticky sessions, which keep the requests that share a routing key, such as a header's value, on one worker.

## Check a spec before it runs

Check a spec in the program that will run it, because each program supports a different set of fields:

- **The gateway.**
  Add `--check-policy-spec` to the start line of a gateway that runs Grand Central itself: it checks the file as a start would, and starts nothing.
  A start refuses a bad spec too, and says where the fault is.
  [Run Grand Central inside the gateway](run-in-the-gateway.md#check-the-file-before-a-start) shows both.
- **The controller.**
  Its `ApplyPolicySpec` call, in the mode `DRY_RUN`, checks a spec and changes nothing.
- **A starting point.**
  The gateway's `--print-policy-spec` prints the spec that its routing flags, such as `--policy`, amount to.
  The gateway accepts that print unchanged as a spec file.

The gateway's check also says what a request reads of its workers under each profile of a spec that passes.
If a request reads every worker, look for the stage, binding or request condition that requires the pass.

A refusal gives the reason, and usually the place of the fault.
The place is a field's path, a binding's number or a profile's name.
For example, this is how a gateway refuses a spec whose `plugins` block names a plugin that it never loaded:

```text
Error: "Grand Central: plugins.team-scorer: no plugin of that name is loaded in this process"
```
