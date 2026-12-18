# Try it in five minutes

You start two fake model servers and one gateway, the program that receives each request and sends it to a server.
Then you send a request, and read back why the gateway chose the server it did.
Last, you change one rule and watch the choice change.

Grand Central is the part of the SMG gateway that chooses a worker for each request.
A *worker* is one model server that can answer requests.
On this page Grand Central runs *in process*: inside the gateway's own program.
It can also run as a standalone service that many gateways ask; that is remote mode, and [Run Grand Central as a service](run-as-a-service.md) covers it.

## Before you start

The build is outside the five minutes: the first build of a checkout takes much longer.
Run it from the root of a checkout:

```sh
cargo build --locked -p smg --bin smg -p mock-worker --bin mock-worker
```

It builds *the gateway* (`./target/debug/smg`), which receives requests and sends each to a worker.
It also builds *the mock worker* (`./target/debug/mock-worker`), a fake model server that answers every chat with "mock".
You need four terminals, `curl` and `python3`; the ports below are just free ports.

## 1. Start two mock workers

In the first terminal, then in the second with port 39412:

```sh
./target/debug/mock-worker --http-base-port 39411 --http-count 1
```

Each prints two lines and stays in the foreground, so use one terminal per worker:

```text
... INFO mock_worker: mock-worker: 1 http from :39411, 0 grpc from :0, model=mock-model
... INFO mock_worker: started 1 mock workers; SIGTERM or ctrl-c to stop
```

Each worker serves one model, `mock-model`.
`--http-count 1` is needed: without it the mock worker starts nothing and exits.

## 2. Print the rules your flags mean

Without Grand Central, the gateway chooses workers by its `--policy` flag.
Grand Central reads a *policy spec* instead: a YAML file of rules for choosing a worker.
The gateway prints the spec that your current flags mean:

```sh
./target/debug/smg launch --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 --policy round_robin --print-policy-spec > policy.yaml
```

The command writes 14 lines and exits without starting the gateway or opening a port.

```yaml
apiVersion: smg.policy/v1
generation: 1
profiles:
  round_robin:
    filter:
    - healthy
    - not-overloaded
    - not-tried
    score: []
    pick: round-robin
bindings:
- match:
    model: '*'
  profile: round_robin
```

A *profile* is one way to choose a worker, in three steps:

| Step | Here | What it does |
|---|---|---|
| `filter` | `healthy`, `not-overloaded`, `not-tried` | Removes workers that are down, overloaded, or already tried for this request. |
| `score` | none | Rates the workers that are left. Round robin rates nothing. |
| `pick` | `round-robin` | Chooses one worker: here, the next in turn. |

A *binding* says which requests use which profile; this one sends every request that one worker answers alone to `round_robin`, whatever its model (`'*'`).

## 3. Ask the spec to keep its decisions

The printed spec keeps no record of its decisions.
Add two lines to the end of the file:

```sh
printf 'explain:\n  sample: 1\n' >> policy.yaml
```

`sample: 1` keeps a record of every decision; the default, 0, keeps none.
Without these lines, asking for a decision answers 404 with `"The policy spec keeps no sample: it sets no explain.sample"`.

## 4. Start the gateway with the spec

A gateway that ran with `--policy` has a start line like this one.
Adding the two Grand Central flags to it fails:

```sh
./target/debug/smg launch --host 127.0.0.1 --port 39410 --prometheus-port 39419 \
  --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 \
  --policy round_robin \
  --grand-central on --policy-spec policy.yaml
```

```text
error: the argument '--policy <POLICY>' cannot be used with '--policy-spec <FILE>'
```

Do not add the two Grand Central flags to the print line of step 2 either: it fails the same way, and its `> policy.yaml` leaves the file empty.
The spec replaces [the routing flags](run-in-the-gateway.md#turn-it-on-with-your-own-spec), so `--policy` must leave the line.
In the third terminal, start the gateway with this line:

```sh
./target/debug/smg launch --host 127.0.0.1 --port 39410 --prometheus-port 39419 \
  --worker-urls http://127.0.0.1:39411 http://127.0.0.1:39412 \
  --grand-central on --policy-spec policy.yaml
```

About 100 lines come out at once.
Look for the one that ends `Grand Central decides in process, by the policy spec policy.yaml`: the gateway has read your spec and taken it.
A start that refuses the spec never prints that line: it ends with an `Error:` line that holds `Grand Central:` and the reason.

Three other lines look wrong but are not:

- "Workers initialized: 0 total, 0 healthy" comes before the workers register.
  A worker is in once its "Activated 1 of 1 worker(s)" line appears.
- A SECURITY POSTURE warning says the gateway runs with no key: every route answers anyone who can reach it.
- The metrics listener opens on `0.0.0.0:39419`, every address, although `--host` says `127.0.0.1`.
  Add `--prometheus-host 127.0.0.1` to keep it on that address.

Wait for both "Activated" lines before you send a request: a request sent sooner meets only one worker.

The gateway watches the spec file: an edit takes force about a second after you save it, with no restart.
The path `policy.yaml` is relative to the folder you start the gateway in.

## 5. Send a request and read its decision

In the fourth terminal:

```sh
curl -s -i http://127.0.0.1:39410/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "mock-model", "messages": [{"role": "user", "content": "Say hello"}]}'
```

```text
HTTP/1.1 200 OK
[...]
x-request-id: chatcmpl-U9eglqalLuICVZyStAPIvqo2

{"id":"chatcmpl-mock","object":"chat.completion","created":0,"model":"mock-model","choices":[{"index":0,"message":{"role":"assistant","content":"mock"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":8,"total_tokens":9}}
```

The request's id is the `x-request-id` header; the body's `"id"` is the same on every request.
Ask for the decision by your own id:

```sh
curl -s http://127.0.0.1:39410/policy/explain/chatcmpl-U9eglqalLuICVZyStAPIvqo2 | python3 -m json.tool
```

The answer is the *decision record*: what the spec chose, and why.
Its main fields, shortened:

```text
"targets": [ { "id": "4712782671277459005", "dp_rank": 0, "url": "http://127.0.0.1:39412" } ]
"top": [ { "worker_id": "4712782671277459005", "score": 0.0, "url": "http://127.0.0.1:39412" } ]
"profile_name": "round_robin", "picker_name": "round-robin", "scorer_names": []
```

| Field | What it tells you |
|---|---|
| `decision.pick.targets[0].url` | The worker the request went to. |
| `decision.trace.top` | The scored workers. Round robin scores nothing, so it lists the chosen one at 0. |
| `profile_name`, `picker_name`, `scorer_names` | The profile that decided, in the spec's own names. |

Send the same request four more times, and read each one's decision the same way: they go to 39411, 39412, 39411 and 39412, because round robin takes turns.

## 6. Change one rule, and watch the decision change

A *routing key* is a value in the request, here a header, that keeps related requests on one worker.
Make the key choose the worker: change three places of `policy.yaml`.

```diff
 apiVersion: smg.policy/v1
 generation: 1
+view:
+  routing_key:
+    sources:
+    - header: x-smg-routing-key
 profiles:
   round_robin:
     filter:
     - healthy
     - not-overloaded
     - not-tried
-    score: []
-    pick: round-robin
+    score:
+    - consistent-hash
+    pick: best
```

The whole file now reads:

```yaml
apiVersion: smg.policy/v1
generation: 1
view:
  routing_key:
    sources:
    - header: x-smg-routing-key
profiles:
  round_robin:
    filter:
    - healthy
    - not-overloaded
    - not-tried
    score:
    - consistent-hash
    pick: best
bindings:
- match:
    model: '*'
  profile: round_robin
explain:
  sample: 1
```

The `consistent-hash` scorer hashes each key to one worker, which *owns* that key, and scores the owner highest.
The `best` picker takes the highest score.
This ring [keeps a session on its overloaded owner](policy-spec.md#a-ring-that-holds-a-key-across-the-overload-veto) by default.
Set `session_key_keeps_overloaded_owner: false` to prefer a free worker.

The `routing_key` block under `view` says where the key comes from, and it is needed.
Without it the gateway starts with no complaint, but every score is 0 and a key keeps no worker.
The profile keeps its old name, `round_robin`, only to keep the edit small.

Save the file, and leave the gateway running.
About a second later its log says `an edit of the policy spec file is in force`, with the number it now runs the spec under.
An edit empties the kept decisions, as a restart does: an id from before it answers 404 with `"No decision of that request id is in the ring"`.
The *ring* is the gateway's store of kept decisions: an older one leaves as new ones arrive.

Send six requests with two keys in turn, and print each decision on one line:

```sh
for key in alice erin alice erin alice erin; do
  id=$(curl -s -D - -o /dev/null http://127.0.0.1:39410/v1/chat/completions \
         -H 'content-type: application/json' -H "x-smg-routing-key: $key" \
         -d '{"model": "mock-model", "messages": [{"role": "user", "content": "Say hello"}]}' \
       | tr -d '\r' | awk 'tolower($1) == "x-request-id:" { print $2 }')
  curl -s http://127.0.0.1:39410/policy/explain/$id \
    | python3 -c 'import json, sys; r = json.load(sys.stdin); print(sys.argv[1], r["picker_name"], r["scorer_names"], "->", r["decision"]["pick"]["targets"][0]["url"], "top:", [(t["url"], t["score"]) for t in r["decision"]["trace"]["top"]])' $key
done
```

```text
alice best ['consistent-hash'] -> http://127.0.0.1:39411 top: [('http://127.0.0.1:39411', 1.0), ('http://127.0.0.1:39412', 0.75)]
erin best ['consistent-hash'] -> http://127.0.0.1:39412 top: [('http://127.0.0.1:39412', 1.0), ('http://127.0.0.1:39411', 0.75)]
[... the same two lines twice more ...]
```

Each key now keeps one worker, and the record shows why: its owner scores 1.0, the other 0.75.
Which worker owns a key follows the workers' URLs, so other ports can give other owners.
To stop, press Ctrl-C in each terminal: the gateway stops after five seconds, a mock worker at once.

## If something goes wrong

| What you do | What happens | What to do |
|---|---|---|
| Keep `--policy` with `--policy-spec` | The start fails, exit 2. | Take `--policy` out; the spec replaces it. |
| Ask for a decision under the printed spec | 404 `EXPLAIN_SAMPLE_OFF` | Add `explain: { sample: 1 }`, then restart. |
| Save a spec that the gateway refuses | The old spec keeps running, and one warning in the log gives the reason. | Fix the file, and save it again. |
| Ask for an id from before an edit or a restart | 404 `DECISION_NOT_KEPT` | Send the request again. |
| Use `consistent-hash` with no `routing_key` | It starts, and every score is 0. | Add the four `view` lines of step 6. |
