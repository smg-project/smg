# Run Grand Central inside the gateway

This page is for an operator who runs one SMG gateway today and wants Grand Central to choose its workers.
It covers the four flags, what runs when you write no spec, and what changes when you supply one.
Here Grand Central runs *in process*: inside the gateway's own program.
Remote mode, where gateways ask a standalone service, has [its own page](run-as-a-service.md).

## What your flags already mean

Every `--policy` value the gateway takes today has a policy spec behind it.
The gateway prints that spec with `--print-policy-spec`, and starts nothing:

```sh
./target/debug/smg launch --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 --policy round_robin --print-policy-spec
```

The commands on this page run the debug build that [the try-it page](try-it.md#before-you-start) makes.
For production, install the gateway by one of the ways that [the repository's README](../../../README.md#quick-start) lists: an image, a Helm chart, `pip install smg` or `cargo install smg`.

The same line with other `--policy` values prints these profiles:

| `--policy` | Scorer | Picker | Anything more |
|---|---|---|---|
| `round_robin` | none | `round-robin` | |
| `random` | none | `random` | |
| `passthrough` | none | `passthrough` | |
| `least_load` | `least-load` | `best` | |
| `power_of_two` | `least-load` | `power-of-two` | |
| `bucket` | `bucket` | `best` | |
| `consistent_hashing` | `consistent-hash` | `best` | `view.routing_key` lists four header sources. |

Each profile keeps the same three filters: `healthy`, `not-overloaded` and `not-tried`.
Each spec has one binding, which sends every request that one worker answers alone to its one profile, whatever its model.
The other three values are `cache_aware`, which is the default, `prefix_hash` and `manual`.
Print each to read its spec.

A gateway that Grand Central chooses workers for always runs a spec.
Either you supply the file, or the gateway builds the spec from its routing flags.

A preset writes no `tenants` entries.
Without `--policy-spec`, the gateway sets `max_priority` under `"*"` to the class number of `--priority-scheduler-default-max-class` when that class differs from `default` or when `--priority-scheduler-config` lists any resolvable tenant.
With the scheduler on or off, each tenant the gateway can resolve from `--priority-scheduler-config` gets its `max_class` number as `max_priority` under `tenants`.
A supplied spec sets its own caps independently of the scheduler's settings.

The gateway reads the scheduler's file once at startup for the spec it builds from flags.
A spec rebuilt for a worker's `policy` label keeps the caps read then.
An edit of the file takes a restart, as it does for the priority scheduler.

A start under the priority scheduler refuses scheduler settings that it cannot read.
A gateway building a spec from flags with the scheduler off warns once and leaves out the caps if it cannot read the settings.
If only some tenant keys are invalid, it warns and keeps the valid keys and the default.

`--print-policy-spec` rejects invalid settings, including unreachable tenant keys, and names the setting at fault.
It also refuses a spec larger than the 131,072 bytes that `--policy-spec` reads, and says the size.
A scheduler file of several thousand tenants prints more than that, so such a gateway runs its built spec and cannot move it into a file.

`--print-policy-spec` also exits 1 when flags leave a served request family (`single`, `pd-pair` or `epd`) without a plan, while still printing the spec.
It names the omitted families and the refusal that left them out.
A start with the same flags under `--grand-central on` refuses to start; pass `--grand-central off` for the built-in policies.
A gateway under a controller starts with such flags and warns once: until the controller's first spec arrives, it answers each such request 501.

## The four flags

| Flag | What it does | Default |
|---|---|---|
| `--grand-central on` or `off` | Whether Grand Central chooses the workers, for the whole gateway. | `on` |
| `--policy-spec FILE` | Runs this spec in place of the one the routing flags mean. | none |
| `--print-policy-spec` | Prints the spec the routing flags mean, then exits. | off |
| `--check-policy-spec` | Checks the file of `--policy-spec` as startup would, lists each profile's stages on success, then exits. | off |

With `--grand-central off`, the gateway's built-in policies choose for this release.
The start then refuses `--policy-spec`: a spec runs under `on` alone.

`--print-policy-spec` needs neither `--grand-central on` nor `--host` and `--port`.
The command line refuses it together with `--policy-spec`.

`--check-policy-spec` needs `--policy-spec`, and the command line refuses it together with `--print-policy-spec`.
[Check the file before a start](#check-the-file-before-a-start) shows it.

The Python launcher takes both switches too: `smg launch` after `pip install smg`, and the image's start command.
It gives the binary's own answers and exit codes, with one difference.
A refusal keeps the launcher's frame: a usage error in its parser's words, and a start's refusal behind a Python traceback that ends in the start's sentence.
Its print reads the routing part of the line alone: no secret, no store setting and no `--schema-config` file.
As with the binary, `--worker-urls` beside a discovery provider register first, and the discovered workers join them.

A gateway that only forwards to an outside provider (`--backend openai`, `anthropic` or `gemini`, without `--enable-igw`) starts no Grand Central even with `on`, and says so in one log line.
Add `--policy-spec`, and such a gateway refuses to start: no routing policy places its requests, so the spec would go unused.
`--enable-igw` turns on IGW (Inference Gateway) mode, the gateway's mode for several models.

## Run with no spec

Grand Central is on by default (`--grand-central on`), and your routing flags keep working.
The gateway builds the spec those flags mean, the same one `--print-policy-spec` shows.
Grand Central then places the gateway's requests.
The spec states the rule of your flags' policy as a profile: its filters, its scorer and its picker.
The worker that a request goes to is not promised to be the one that the built-in policy would choose.

The built-in policies skip a worker at 8 waiting requests or 80 percent KV-cache use.
Under Grand Central, plain workers omit both limits by default so conversations keep their cached text.
Pass `--worker-overload-protection` to restore both limits, or state either threshold flag alone.
Prefill/decode pairs keep both limits by default.

With no spec file, a worker's `policy` label still names the policy of its model's *single* requests, those that one worker answers alone, as with the built-in policies.
A worker's *labels* are the `key=value` pairs that it registers with: the body of a `POST /workers` call carries them as a JSON object, `"labels": {"policy": "round_robin"}`.

## Turn it on with your own spec

Save a spec to a file, for example by the print above.
Start the gateway with `--grand-central on --policy-spec FILE`, and take your routing flags out:

```sh
./target/debug/smg launch --host 127.0.0.1 --port 39410 --prometheus-port 39419 \
  --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 \
  --grand-central on --policy-spec policy.yaml
```

The spec replaces the routing flags, so the gateway refuses each of them by name.
That covers:

- a policy name (`--policy`, `--prefill-policy`, `--decode-policy`, `--encode-policy`) and a policy's own settings;
- the overload flags (`--worker-overload-protection`, `--disable-worker-overload-protection`, `--worker-overload-waiting-requests`, `--worker-overload-token-usage`) and the shed flag (`--worker-overload-shed`);
- the warm-up settings (`--worker-warmup-secs`, `--worker-warmup-share`, `--worker-warmup-blocks`, `--worker-warmup-thin-ratio`, `--worker-warmup-divert-every`) and the pairing setting (`--pd-pairing-mode`);
- `--routing-key-override`, `--grouped-dp-sticky` and `--dp-minimum-tokens-scheduler`.

A supplied spec states its own load limits.
Without one, the gateway writes active thresholds under `worker_load_<plan>`:

- for `pd-pair` and `epd` roles, 8 queued requests and 0.8 KV usage by default;
- for `single`, only thresholds you state (or both with `--worker-overload-protection`);
- for HTTP PD's `single` binding without `--enable-igw`, which sends token counts to prefill workers, both by default, as on pairs.

`--print-policy-spec` shows these limits.

A ready worker can serve as soon as it joins, including an HTTP worker without a load endpoint.
The limits use the worker's latest load record at any age.
A worker that reaches a limit regains capacity once its load falls to 90 percent of that limit (`reopen_at_percent: 90`).
Write `reopen_at_percent: 100` in a supplied spec to reopen immediately below the limit.

On local registration or update, the gateway drops worker threshold overrides and logs the worker's address.
Set the limits in the policy instead.

When no binding of the generated spec has a load limit, the spec writes `overload.enabled: false` on each binding.
This keeps a standalone controller's default thresholds off.
Where a pair has limits beside a bare `single` binding, as under `--enable-igw`, the switch stays on for pair roles while plain `single` workers omit controller defaults.
A standalone gateway ignores that switch in supplied overload blocks, even where it defaults to true, and names all such switches in one startup warning.
Under a controller, the gateway applies the same role-scoped switch to default-judged followed workers.

The gateway warns if a profile steers with `not-overloaded` or refuses overloaded pools and its role has no load limit.
The warning names the role and binding, or the profile for an implicit binding.
A bare `has-capacity` inherits its binding's refusal, including on a compare profile's unchanged sides.
Turning protection off without requesting refusal suppresses the missing-limit warning.

On a standalone gateway, `/readiness` ignores overload and `smg_workers_overloaded` reads 0.
Under a controller, followed workers' vetoes count in `smg_workers_overloaded` while the link stands and, with shedding on, filter EPD `/readiness`.
Watch `smg_policy_admission_load_limit_use_ratio` and `smg_policy_admission_load_limit_workers`.

The command line refuses a replaced flag once you type it, even at its default value.
For example, `--policy round_robin` with `--policy-spec` stops the start with exit 2:

```text
error: the argument '--policy <POLICY>' cannot be used with '--policy-spec <FILE>'
```

Some facts about the file:

- A gateway that runs alone watches the file: an edit takes force with no restart, and [Edit the file while the gateway runs](#edit-the-file-while-the-gateway-runs) has the rules.
- A relative path is read from the folder you start the gateway in.
- A file with the extension `json`, in any letter case, is read as JSON, and any other name as YAML.
- The start prints `Policy: spec policy.yaml` as soon as it has read the command line.
  A start that refuses the file prints that line too, then an `Error:` line that holds `Grand Central:` and the reason.
- Once the gateway has taken the spec, one log line says `Grand Central decides in process, by the policy spec policy.yaml`.
- Under `--enable-igw`, or a discovery flag that turns IGW mode on, the start prints no `Policy:` line.

## Upgrade a saved ring

Keep the saved `smg.policy/v1` file during a rolling upgrade.
With the setting omitted, a lone plain `consistent-hash` under bare `best` still [keeps a session on its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto) while the binding steers.

Upgrade every gateway and controller that reads the file before printing it again or adding `session_key_keeps_overloaded_owner`.
Older builds reject either value.
The `consistent_hashing` preset prints `true`.
Set `false` to make a session follow `not-overloaded` like a client key.

## Check the file before a start

Add `--check-policy-spec` to your start line, and the gateway checks the file without a start:

```sh
./target/debug/smg launch --host 127.0.0.1 --port 39410 --prometheus-port 39419 \
  --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 \
  --grand-central on --policy-spec policy.yaml --check-policy-spec
```

```text
Grand Central: the policy spec policy.yaml passes this gateway's checks
Grand Central: stages named by each profile
- "round_robin": filter=["healthy", "not-overloaded", "not-tried"] score=[] pick="round-robin"
```

The first line and exit 0 mean that a start of the same command line would take the spec.
Where a start would refuse the spec, the check prints the start's own `Error:` line, and the exit is 1.
A line that the command line itself refuses exits 2, as at a start.

The check lists every profile in `profiles` once, in name order, including compare profiles, canaries and profiles that no binding names.
Each row gives the stage names under `filter`, `score` and `pick` in the order the spec lists them.
An empty list appears as `[]`.
Built-in scorers and pickers written with parameters show them in compact JSON.

For `pick: best`, the row ends in `pick="best"`.
For `pick: {best: {sample: 4}}`, it ends in `pick={"best":{"sample":4}}`.
The row shows the configured sample size.
Whether a request [can use the sample](stages.md#best-with-a-sample) also depends on the other stages, the pool size and the lists the host supplies.
For example, a `kv-pressure` spread or ceiling below 1 sends `prefix-affinity` to the full pool, and the row shows that limit.

A script can read just the pass line and close the pipe.
Other errors writing or flushing stdout make the command fail.

The check starts nothing: it binds no port and reaches no worker, so a pipeline can run it before a rollout.
Keep the rest of the start line as you run it, because [the start's refusals](#what-the-start-refuses) read it too.
For example, a spec that holds requests is refused beside `--priority-scheduler-enabled`, and passes without that flag.

The check reads the files that a start reads while it builds its configuration, such as the listener's certificate.
It does not read a file that a start opens later, such as the controller's root certificate of `--grand-central-ca-cert-path`: a pass says nothing of such a file.

A start takes a spec that has no binding for some of the requests that it serves: it says so in one warning, and answers each such request 501.
The check prints that warning on stderr as a `WARNING:` row, in the start's own words, and still exits 0.
Under `--enable-igw`, a spec that binds single requests alone passes with this row, which names the [plans](glossary.md#how-a-decision-works) that the spec lacks:

```text
WARNING: Grand Central: the policy spec in force binds no plan for the requests that need these plans: pd-pair, epd. Each such request is answered 501 no_policy_plan_for_model
```

Each such row is the word `WARNING:`, then the warning's message and its fields, such as `name=value`, as a line of a start's text log ends.
It holds no time, no level and no source file, and a warning is one row: a line break in it is spelled out.

The check prints such a row for each line that a start logs at the warning level or above while it checks the spec.
A line at the error level is a `WARNING:` row too.
A start's warning outside that check is not printed, except for the spec warnings below.
A warning about the command line itself, such as a flag that the line ignores, still goes to stderr, as at a start.

A start can also warn when it takes a spec, and the check prints each warning as one row once the spec passes.
One is for [a hash ring that no request can key](policy-spec.md#the-requests-key): its row names the spec's generation and each such binding by its place.
One is for [a spec that reads the estimate](policy-spec.md#the-estimated-uncached-tokens) at a depth of 256 blocks or fewer.
A spec that a start would refuse prints its `Error:` line alone.

Another is for a `pd-pair` or `epd` binding that stands behind a `single` binding which shares a model with it.
A pair's request that the `single` binding matches is declined, and the pair's binding is not reached.
No row is written where a binding ahead of the `single` one takes those pairs first.
The row names both bindings by their places, and says to write the pair's bindings first.

Another names any binding hidden behind an earlier unconditional binding of the same plan.

Another is for [values of the priority table that stand above every cap](policy-spec.md#tenants): no request can claim them.

Another names each queue that allows eviction through [`preemptible`](policy-spec.md#admissions) when no higher queue sets `can_preempt: true`.

Another is for a binding or side whose scorer does not order that phase, such as [`bucket`](stages.md#bucket) outside `prefill`, where it returns `0.0`.
Profiles reachable via `override: allowed` count too.

## Edit the file while the gateway runs

A gateway that runs alone watches its spec file, and an edit takes force with no restart.
The file system tells the gateway when the file changes, and the gateway reads the file once it has stood still for a second.
So an edit takes force about a second after the file is written, and a file caught half written is not read.
A file that a mounted volume swaps, such as a ConfigMap's, is read at the swap.

The gateway also looks at the file every 30 seconds, for a file system that tells nothing: there an edit takes force within about half a minute.
A file that is mounted alone into a container tells nothing either: mount its directory instead.
Nor does a link whose target changes in another directory.
Where the gateway cannot watch the file's directory it says so in one warning, and looks at the file once a second.

The start says that the file is watched, and each edit that takes force is one log line:

```text
the policy spec file is watched: an edit takes force with no restart path=policy.yaml
an edit of the policy spec file is in force generation=2
```

`generation` is the number that the gateway now runs the spec under, and `smg_policy_spec_generation` shows it too.
Each edit takes the next number, whatever `generation` line the file writes.

The gateway checks an edit as a start checks the file, and logs the warnings that a start logs for it.
So `--check-policy-spec` on your start line tells you beforehand whether a start would take the edited file.
An edit must pass that check, and it must also leave the words listed below as they are.
An edit that the check refuses changes nothing: the spec in force stays, and one warning gives the reason.

```text
an edit of the policy spec file is refused: the spec in force stays rejected=not a policy spec in yaml: did not find expected node content at line 3 column 1, while parsing a flow node
```

`smg_policy_spec_apply_total{result="rejected"}` counts such an edit once, not once a second.
A file that cannot be read is refused the same way, and so is one that changes at five looks in a row.

An edit keeps what the gateway holds of its work:

- A decision under way ends under the spec that it began under.
- A session keeps its worker.
- The record of the prompts sent to each worker stays, unless the edit changes how that record is kept.
- A profile whose name and text the edit leaves alone keeps its state: [What a new spec keeps](guarantees.md#what-a-new-spec-keeps) has the rules.
- A request that waits in an admission's queue waits on.
- An edit applies to requests read after it.
- A request read just before an edit counts against the `"*"` entry of the new spec where it caps a tenant that the old spec did not read.

An edit empties the kept decisions, as a restart does.

Two parts of a spec take a restart, because the gateway reads them at its start alone.
One is `plans.pd-pair.pairing`.
The other is the workers of a binding's [`shadow`](policy-spec.md#a-shadow), with what its copies are placed by; its `percent` and `live_workers` take no restart.
An edit that changes one of them is refused, and the warning names it.

An edit cannot turn on `explain.sample` or `issue_session_id` while the spec in force has neither.
A gateway that runs alone writes a request's own id only where it started under one of the two.
Such an edit is refused, and the warning names the words: restart the gateway to turn one on.

A gateway under a controller does not watch its file.
It starts with the file's spec, and runs the controller's spec from the first push on.

## Check it, restart it, turn it off

Three signs show that Grand Central places the gateway's requests.
At the start, one log line begins `Grand Central decides in process`.
While the gateway runs, `/policy/explain/{id}` answers each caller it admits with a record, or with a 404 whose code is not `GRAND_CENTRAL_OFF`.
[Reading a decision](#reading-a-decision) says whom the route answers.
Under your own spec, the `policy` label of `smg_worker_selection_total` holds a profile's name (or `other` past the process-wide profile label limit; [the metrics page](metrics.md#the-selections-policy-label) has every case).

A restart reads the spec again.
At the stop signal the gateway fails `/readiness`, and still takes new connections for five seconds by default (`--shutdown-settle-secs`), and never for more than half of `--shutdown-grace-period-secs`.
Requests in flight then get the rest of `--shutdown-grace-period-secs` to finish: 180 seconds by default, counted from the signal.
A request that the spec holds in a queue is refused at once: a 503 with the code `server_shutting_down`.

A fleet of gateways with no controller takes a new spec one file at a time, in any order.
Each gateway reads its own file and decides alone, so the old spec and the new one run side by side until the last file is written.

To turn Grand Central off for this release, restart with `--grand-central off`.
Take `--policy-spec` out, and put back the routing flags that the spec replaced: the built-in policies choose, as before.

## Run several gateways

Under `share: auto`, the default, each gateway takes one part of a limit, of as many parts as there are gateways.
A gateway learns that count from one source, and with none it estimates its own share once workers average 16 in flight.

| Source | When | What it counts | A dead gateway leaves the count |
|---|---|---|---|
| Kubernetes (`--router-selector`) | With Kubernetes discovery. The mesh's count is then not read. | Router pods that are Ready and not terminating. | When its pod ends or stops being Ready: seconds for an exited container, 30 seconds for a hung one under the chart's readiness probe. |
| The mesh (`--enable-mesh`) | Where the mesh runs and no router selector does. | This gateway and other `Alive` or `Suspected` members, one per address; at startup, `--mesh-peer-urls` peers floor the count until membership reaches it or initial probing finishes. | At its second failed probe, when it turns `Down`: 1 to 3 seconds for an exited process, 20 to 80 seconds for a hung host. |
| Found share (fallback) | With no router selector, no mesh, and no controller. | Own in-flight over reported running and waiting, per 5 s window once averaging 16 or more. | Peers' ratios rise as its requests finish; joining saturated peers stays skewed while all gateways stay saturated. |

Under the mesh, the time from a peer's loss to the new share has three parts:

- **Mesh detection:** a gateway probes one member a second and marks a dead peer `Down` at its second failed probe.
  That takes 1 to 3 seconds for an exited process, or 20 to 80 seconds for a hung host (10 seconds a dial and up to three relays).
- **The notice:** the mesh wakes the gateway count as soon as membership changes, adding no poll wait.
  A 30-second safety read stays as a backstop.
- **Engine upkeep:** the engine applies the new count on its next 1-second upkeep sweep, adding up to 1 second.

Two member names at one address count once: a gateway that restarts on its socket takes a new name.
A pod watch never writes a ready pod over a gateway's own live entry, and its entry counts once the gateway answers for it.
The count never falls under 1.
Under a router selector, `auto` does not count gateways outside it that share the workers: write the share as a number there.

Where an admission follows `share: auto` under a router selector, the mesh or a controller, `/readiness` answers 503 until the first count, with the reason `no count of gateways yet`.
Under Kubernetes discovery, a fleet that starts together counts 1 at each gateway until its peers turn Ready, so for those seconds the parts sum to more than the whole.
A gateway that finds its own share starts ready, with the whole of each limit until its first estimate.

A gateway that starts while the Kubernetes API is unreachable turns ready once its watch lists the pods.
One whose Kubernetes client settings cannot be read never turns ready, with or without a mesh.
A mesh that knows no other gateway answers 1 once the first dial of each join peer (`--mesh-peer-urls`) has ended, and at once with none.

A gateway that stops leaves the mesh before it drains, so its peers take its part while its last requests still run.
In a network partition, the mesh alone counts only its own side, so the parts sum to more than the whole until it heals.
The Ready pods are counted alike on both sides, since every gateway reads the one Kubernetes API.
A gateway cut off from that API keeps its last count, so its part can be stale.

### What a mesh shares of cached prompts

Under `--enable-mesh`, gateways tell each other once a second which worker they sent a prompt to.
A request that arrives at another gateway can then go to the worker that holds its prefix.

| A request | Shared |
|---|---|
| Routed by its text to a single worker, as an HTTP chat | Yes, where the cache index is a tree, the default |
| Routed by token ids: a gRPC worker, `input_ids`, the routing-tokens header | Not yet. A worker that pushes cache events tells each gateway itself |
| Placed on a prefill-decode pair | Not yet |

The start says the same in one warning.

- **A late gateway:** one that joins learns a model's prompts from its first repair, keeping each prompt's peer age.
- **Workers:** a gateway drops what it hears of a worker that it does not know, that does not serve the prompt's model, or that is host-local (ZMQ or an InferencePool).
- **`/flush_cache`:** it empties the record of the gateway that takes the call, as under classic (cross-gateway flush propagation is tracked in #15028).
  Its peers keep theirs, so a later peer repair or send can name the flushed worker again until peers evict or flush it.
- **Classic gateways:** one that runs the classic policies shares with one that runs Grand Central.
  Where a worker serves several models, the two kinds share the prompts of its first model alone.

**Prompts cross the mesh.**
A gateway sends a hash of each prompt.
A peer that lacks the text asks another gateway, whose answer carries the prompts of that model whole.
Without `--mesh-tls-ca-cert`, `--mesh-tls-cert` and `--mesh-tls-key` they cross the network in clear text, as between classic gateways.

## What the start refuses

The gateway checks the spec before it serves a request.
It refuses to start on any of these, and names the field:

| What the spec holds | Why the start refuses |
|---|---|
| Bindings that differ on `overload.shed_when_all_vetoed` | Its routes read one value of `overload.shed_when_all_vetoed`. |
| A `match.tenant` that is not of the form `auth:`, `header:`, `ip:` or `anonymous` | No request can have another form. |
| A `header:` tenant while the trusted tenant header is off (`--trust-tenant-header`) | No request has that form then. |
| An [admission](glossary.md#holding-requests) with a `scheduler` together with the gateway's priority scheduler | Only one of the two may hold requests. |
| A profile whose name begins with `audit/` | A controller keeps that prefix for the profiles of an [audit](guarantees.md#an-audit). |
| Any spec, beside `--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` or `--prefill-queue-timeout-secs` | Under a spec that cap is a load limit of the `prefill` role on `candidate.in_flight`, and a pair waits in the spec's queue: see [With the gateway's own waits](hold-low-priority-requests.md#with-the-gateways-own-waits). |

The table is not the whole list.
For a field's own rules, see [the policy spec's page](policy-spec.md).

The gateway starts with a spec that has no binding for single requests, and says so in one warning.
It then refuses every single request: the answer is a 501 with the code `no_policy_plan_for_model`.
A prefill-decode gateway serves a request by a *pair* of workers: one reads the prompt (prefill) and another writes the answer (decode).
Over HTTP, the token-count request of such a gateway (`/v1/messages/count_tokens`, which counts a prompt's tokens) is a single request, and it is refused too.

With no `--policy-spec` and under no controller, the start also refuses `--priority-scheduler-enabled` where your other flags make a pair wait.
A request waits in one hold alone, and the priority scheduler holds it already.
A pair waits where `--prefill-max-inflight-requests-per-worker` sets a prefill cap, in a pair gateway or under `--enable-igw`.

A pair also waits where the decode admission holds a dispatch: the gateway's limit on what a decode worker runs at once.
The decode admission holds one for a pair over gRPC or ZMQ and under `--enable-igw`.
It holds none where you state `--disable-pd-admission`, or `--pd-admission-wait-secs 0`: with no wait it refuses at a full worker.

The refusal names three ways out.
Switch the scheduler off; or set no prefill cap and state `--disable-pd-admission` or `--pd-admission-wait-secs 0`; or hold requests by priority in the queues of a spec's [admission](glossary.md#holding-requests).
A gateway of single workers without `--enable-igw` starts with both flags, as before.

## What changes for your metrics

Most of the gateway's metrics keep their names, and the shipped dashboard reads those names.
The request, HTTP, worker health, cache-event and prefill-decode families are unchanged.
`smg_worker_selection_total{policy}` stays.
Under your own spec its `policy` label holds the profile's name, for a single request and for each side of a pair.
Past the process-wide profile label limit it collapses to `other`; [the metrics page](metrics.md#the-selections-policy-label) has every case.

Some families are new with Grand Central:

| Family | What it counts |
|---|---|
| `smg_policy_compare_decisions_total` | Compare decisions next to live ones. |
| `smg_policy_faults_total` | Panics that Grand Central held and counted. |
| `smg_policy_admission_*` | What a spec's admissions count. |
| `smg_policy_sheds_total` | Refusals that Grand Central answered, by reason and name. |
| `smg_policy_placed_without_controller_total` | Requests a gateway under a controller placed by itself, by why. |
| `smg_policy_spec_generation`, `smg_policy_spec_apply_total` | The number of the spec the gateway's own engine runs, and the specs it took or refused. |
| `smg_policy_hosts` | The count of hosts that an admission's `share: auto` divides by: the gateways its `--router-selector` or, without one, its mesh counts, or its controller's count. It reads 0 with neither. |
| `smg_policy_session_table_full_total` | Keyed decisions a full session table turned away at lookup. |
| `smg_peer_prefix_sources_total`, `smg_peer_prefix_source_tokens_total` | The prompts given a peer to [read a cached prefix from](route-by-cache.md#read-a-prefix-from-another-worker), and the tokens the peers held for them. |

Eight families stop, since the built-in policies alone write them.
Four are the per-policy branch counters of `cache_aware`, `manual`, `consistent_hashing` and `prefix_hash`.
`smg_routing_key_source_total` stops with them.
So do three more that `cache_aware` alone writes: `smg_kv_index_lookup_seconds`, `smg_cache_aware_prefix_margin_held_total` and `smg_policy_inflight_reconciled_total`.
The shipped dashboard's panel `Cache-aware decisions by branch` reads one of them, and stays empty.

## Your cache flags, as spec words

With no spec file, the gateway writes four `cache_aware` flags into the `prefix-affinity` scorer:

| Gateway flag | `prefix-affinity` parameter |
|---|---|
| `--overlap-decay` | `decay` |
| `--selection-temperature` | `temperature` |
| `--selection-accounting-ttl-ms` | `accounting_ttl_ms` |
| `--balance-uncached-credit` | `spill.uncached_credit` |

Under `--cache-index hash` it leaves `decay` out, as the built-in policy reads no decay there.
Beside your own spec the four cache flags are refused, so write these parameters on the scorer yourself.

## Reading a decision

Set `explain: { sample: 1 }` in the spec, and the gateway keeps a record of every decision.
The records stand in a ring: an older one leaves as new ones arrive.
Read one at `/policy/explain/{id}`, where the id is the one the response's `x-request-id` header shows.
A request whose body states an id of its own, on a route that reads it, is kept under that id.
[The try-it page](try-it.md) walks through it.

With no key of any kind configured, this route answers anyone who can reach the port that serves it.
With per-tenant keys alone (`--tenant-api-key`), no shared key (`--api-key`) and no control-plane auth (`--control-plane-api-keys` or `--jwt-issuer`), it answers nobody.
