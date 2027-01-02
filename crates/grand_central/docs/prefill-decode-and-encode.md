# Prefill-decode and encode

<!-- documents: 2 -->

This page is for an operator whose fleet splits a request's work across roles: prefill workers, decode workers, and encoders for images and other media.
A *prefill* worker reads the prompt, and a *decode* worker writes the answer from it.
The prefill hands its work to the decode as a KV cache, so the two workers of a pair must be able to exchange one.
An *encode* worker turns an image or other media item into input for the prefill.
A binding's *plan* says which roles one decision covers.

Read [How a decision works](how-a-decision-works.md) first, and [the policy spec's page](policy-spec.md) for the shape of a spec.

## The three plans

| `plan` | Profiles the binding names | What Grand Central picks |
|---|---|---|
| `single` (the default) | `profile` | One worker. |
| `pd-pair` | `profile.prefill` and `profile.decode` | A prefill worker and a decode worker that can accept its KV cache, in one decision. |
| `epd` | `profile.encode`, `profile.prefill` and `profile.decode` | A pair, then an encoder for each media item. |

Each role is one *side* of the plan, with a profile of its own.
A single request passes over a binding of `pd-pair` or `epd`, so a spec writes those bindings first.
Behind one that asks a fact of the request, it writes one of the same plan, `overload` block and models that asks none, ahead of the `single` binding.
A pair's request passes over no binding: it is declined where a `single` binding matches it first.

A single request needs `single`, a pair needs `pd-pair` or `epd`, and a request with media items needs `epd`.
Which of the three a request is depends on how the gateway serves its model: by single workers, by pairs, or by pairs with encoders.

## A worked example

This spec picks each side of a pair by round-robin:

```yaml
apiVersion: smg.policy/v1
profiles:
  prefill:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score: []
    pick: round-robin
  decode:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: []
    pick: round-robin
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: prefill, decode: decode }
```

| Filter | Side | What it reads |
|---|---|---|
| `has-capacity` | Prefill | Whether the worker is under the gateway's limit of prefill requests in flight, `--prefill-max-inflight-requests-per-worker`, and no older request is queued. With the flag unset, every worker passes. |
| `has-room` | Decode | Whether the worker can run one more request now, by the window it reports, or already has a place reserved for this request. |

Each of the two filters reads a yes-or-no value that the gateway sets for the worker.
Beside `--policy-spec` the gateway refuses `--prefill-max-inflight-requests-per-worker`, so that value is yes for every prefill worker there.
The crate's [pair presets](presets.md) add the two filters the same way, each after `not-overloaded`.

## How a pair is picked

1. The decode profile's [hard filters](how-a-decision-works.md#terms-on-this-page) decide which prefill workers have a partner: a decode worker they can pair with.
2. The prefill profile picks among those prefill workers.
3. The decode profile then sees only the decode workers that can pair with that prefill.
4. If it finds none, Grand Central can try the next prefill worker that the first pick listed.

## How strictly a pair must match

`plans.pd-pair.pairing` says how strictly a prefill pairs with a decode:

```text
plans:
  pd-pair:
    pairing: lenient
```

A worker reports these facts, and the gateway and the controller read them the same way:

| Fact | Where a worker reports it |
|---|---|
| Runtime | Its registration or its discovery. |
| KV transport | Its `kv_connector`, or the label `disaggregation_transfer_backend`. |
| NIXL Push tensor-parallel width | The label `nixl_tp_size`. |
| KV layout | The labels `kv_cache_dtype`, `page_size`, `attention_backend` and `model_dtype`. |
| Version | The label `version`. |
| Pairing protocol | `pairing_protocol`, which the operator sets. |

| `pairing` | What it rejects |
|---|---|
| `off` | Only the incompatibilities that apply in every mode. |
| `lenient` (the default) | A known difference in the runtime, the transport, the pairing protocol or a KV layout fact. |
| `strict` | Also a missing runtime or transport, a fact other than the version that one worker alone reports, and different versions when both report one. |

The same setting applies to the pair inside `epd`.
Under `lenient` and `strict`, a shared pairing protocol skips the remaining transport, KV layout and version checks.
The runtime check and the rules below still apply.
A KV layout fact that neither worker reports is never compared.

These rules apply in every mode.

- An HTTP-only worker pairs only with an HTTP-only worker.
- Two workers that are not HTTP-only never pair when their known runtimes differ, even under `off`.
- A vLLM `NixlPushConnector` worker pairs only with another Push worker of the same tensor-parallel width.
  This excludes Pull workers and workers with no reported connector, even with a shared `pairing_protocol`.
- Some workers report a prepared-input contract: the form in which an encoder prepares a request's media for the pair.
  A gateway pairs two workers only when both report the same contract or neither reports one, even under `off`.

A gateway that builds its spec from its flags pairs by its `--pd-pairing-mode` flag.
A gateway that runs a spec you supply pairs by that spec's `pairing` value, and ignores the flag.
Under a controller, the gateway uses the `pairing` value of each spec the controller pushes.

### Workers under the controller

The controller pairs workers by what their labels report, and reads the labels as a gateway does, the prepared-input contract among them.
Its discovery writes the pairing protocol and the KV connector among a found worker's labels.
A worker registered over the registration RPC takes its runtime from that call's `spec.runtime` field, not from the policy spec.
If neither worker reports a transport, use `lenient` or `off`.

## Pick the decode after the prefill

`plans.pd-pair.decode` says when the decode side is picked:

| `decode` | When |
|---|---|
| `with-prefill` (the default) | Both sides in one decision. |
| `after-prefill` | The first decision picks both sides, and the decode is picked a second time, once the prefill has answered. |

The gateway honours `after-prefill` on its HTTP pair router and on its gRPC pair route, with or without a controller.
Each route asks for that second pick when the prefill has answered.
Under a controller the gateway waits up to `--grand-central-answer-wait-ms` for each pick, 5 ms by default.
With no controller, or where the gateway's own engine made the first decision, the gateway makes the second pick itself.
If the second answer picks no decode, or no answer comes within the wait, the route uses the decode from the first answer.

A controller picks no second decode if the prefill worker's registration changed after the first pick.
Nor does a controller that became leader after the first pick: it does not know the registration that pick read.
The route then uses the decode from the first answer, which matched the prefill worker as it was.
The gateway's own second pick is held the same way: it picks no second decode if the prefill worker was registered again after the first pick.

The decode is picked a second time only when the route sends the prefill first and waits for its answer.
A pair whose two sides are sent together stays with its one decision.
So does a pair on the HTTP pair router whose KV transport tells the prefill its decode worker up front.
So do a request that asks for more than one choice on the HTTP pair router, and a batch on the gRPC pair route.

## Encode with a pair

```yaml
apiVersion: smg.policy/v1
profiles:
  encode:
    filter: [healthy, not-overloaded, not-tried]
    score: [consistent-hash]
    pick: best
  prefill:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
  decode:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    plan: epd
    profile: { encode: encode, prefill: prefill, decode: decode }
```

Grand Central first picks a pair whose prefill can accept the encoders' output.
It then picks an encoder for each item, among the encoders that serve that prefill.
A request with no media items needs no encoder, and is placed as its pair alone.

- The gateway states each item's content hash as its key, so an encode profile with `consistent-hash` can place each item by that hash.
  Where the encoders push their encoded output to the prefill, it can also state one key over all the hashes, which places the items together.
- Images and videos need an encoder that accepts images, and a request can also need a decode worker that accepts them.
- A decode worker is held to that on one runtime alone, the one whose encoders push their output: a decode of any other named runtime takes the request.
- Every choice is made before anything is sent.
- An [admission](admission.md) holds an encode request as it holds a pair's, with an item or with none: a held request takes no encoder until its turn.
  [What works where](what-works-where.md) lists the programs.

### Overloaded encoders

When overload shedding is off (`overload.shed_when_all_vetoed: false`, the default), Grand Central lifts the overload veto on encoders only where no healthy encoder under its thresholds can take the request's items.
A model can have two encode classes, such as two runtimes, two connectors, or two revisions during a rolling upgrade.
One open encoder, in either class, keeps the veto on every overloaded encoder of the model.

When all encoders of one class are over their load limit and no open encoder serves a usable pair, Grand Central answers a media request with 503 `no_available_workers`.
The classic policies take an overloaded encoder there instead.
If an open encoder serves a prefill under a [liveness doubt](glossary.md#how-a-decision-works), Grand Central uses that prefill, while the classic policies take a healthy pair behind an overloaded encoder.

To avoid 503s when moving from the classic policies, add encoders to the overloaded class or raise the encoders' load limit ([Overload](policy-spec.md#overload) says where each host reads it).

### What the controller reads from a registration

The controller decides an encode request by what each worker's registration states.
The gateway's built-in policies read a worker's labels and its runtime, and the two part in three cases.

- **An encoder's form of handoff.**
  The controller takes the form that the registration states in `spec.encode.handoff`, whatever the encoder's runtime.
  The built-in policies take the form from the runtime.

- **A label that takes an encoder's transfer back.**
  A registration with no `spec.encode` block keeps the worker's earlier block, so the controller still hands that encoder items.
  The built-in policies read the label as it stands.
  To take the transfer back at the controller, register an empty `spec.encode` block.

- **An encoder that says it processes references.**
  The controller hands such an encoder references under any form of handoff.
  The built-in policies hand an encoder that meets its prefill at a rendezvous processed items alone.

In each case the gateway holds each encoder that the controller names to its own reading.
Where the two part, it drops the controller's answer and decides by itself, so the request is served or refused as the built-in policies would.

## What the gateway's spec binds

When a gateway that runs without `--enable-igw` builds a spec from its flags, the mode decides the bindings:

| Gateway mode | What its spec binds |
|---|---|
| Single workers | One profile, for every model. |
| Prefill-decode, over HTTP | A pair binding, then the main policy's profile for every other request. |
| Prefill-decode, over gRPC or ZMQ | The pair binding alone. |
| Encode-prefill-decode | One `epd` binding, and no single request. |

Over HTTP the second binding serves one kind of request: a call that only counts a prompt's tokens, which the gateway sends to one prefill worker.
With `--enable-igw`, the gateway binds one `epd` plan first in every mode, then the main policy's profile for every other request.
To see the spec your own flags build, run the gateway with `--print-policy-spec`.

## Limits

- Under a controller, a second pick asked right behind the prefill's send can be answered `Busy` under `decode_prefill_not_held`: the controller has not yet recorded that send.
  The gateway asks once, so the route then uses the decode from the first answer.
- A sessions rule places no encode item.
