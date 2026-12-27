# The controller bed

A cell that states `controller` runs Grand Central as a controller of its own.
Its gateways follow that controller and place no request by themselves while it answers.

## What starts, in order

1. The mock workers, as in every cell.
2. The leading replica, named by the first entry of `controller.replicas`.
   It reads the cell's `spec.yaml` and watches a manifest of the workers, `workers.json` in the run folder.
   For disaggregated roles, the manifest carries each worker's `worker_type` and `bootstrap_port`, and the replica starts with `--pd-disaggregation` or `--epd-disaggregation`.
   Its file discovery reconciles the manifest at startup and on every `join`, `leave` or `replace` step.
   It reads each worker's load every 100 ms over HTTP.
3. Each gateway of `gateways`, in order, with `--grand-central-address`, `HOSTNAME=gateway-e2e` (so its stated controller identity is `gateway-e2e-<port>`), and the same spec file.
   It is given no worker and reads no load: it follows the controller's worker list.

The bed is up once the controller answers ready and each gateway lists every worker as healthy.
The cell's first request may go out at once: no step waits for a load report.
A `send` names its gateway with `via` (unwritten, the first), and a `metric` names a gateway, the leader or `each` gateway with `of`.

## A gateway that restarts or is replaced

A script can end a gateway with `kill`, restart it under the same name with `restart` (same ports, so the same `gateway-e2e-<port>` identity and immediate lease release on its first `Hello`), or replace it under a new name with `replace` (new loopback ports, so a new `gateway-e2e-<port>` identity while the old name's leases stay counted through its 10 s grace period).
Any open requests held by that gateway are kept connected across `SIGKILL` so no client-disconnect release precedes the crash, then discarded once the process is reaped.

## A controller that fails

A script ends the controller's process with `kill`, starts a new one with `restart`, and freezes and wakes it with `pause` and `resume`.
Each step ends as soon as the process is in its new state, so the script says what it waits for next:

| After | What holds at once | What a script waits for |
|---|---|---|
| `kill` | The process is gone, and each gateway finds its connection closed. | Nothing: a gateway places the next request itself, counted under `no-session`. |
| `pause` | The process stands and answers nothing. | Nothing: a gateway waits its answer wait for each request, counted under `late`. |
| `resume` | The controller answers ready again. | Nothing behind a freeze of under a second: the controller decides the next request. |
| `restart` | The new process answers ready. | The controller's decisions: see below. |

A freeze is kept under a second.
A controller that is frozen past its lease's renew deadline, two seconds, wakes with no lead and takes it again, and its gateways dial again meanwhile.
One frozen for about ten seconds finds that its gateways gave the session up: they count their placements under `no-session` from then on.

A restarted controller decides nothing until its worker list is proven: five seconds behind the last change of a worker's status.
Until then it answers each ask `Busy`, and no series says when that ends.
It states its count of gateways ten seconds behind its take, which is later where the workers' probes settle within five seconds, as a mock worker's do.
So a script waits with `until` for `smg_policy_hosts` on the controller's page, and sends the requests that it expects the controller to decide behind that wait.

A cell that expects a gateway to place or to refuse by itself states each count: [the rules](invariants.md#decisions-under-a-controller) hold every count that the cell does not state.
A gateway whose spec divides a budget by the count of gateways is not ready until its engine has put a first count in force: `until: { ready: each }` waits for that.
Under a share written as a number a gateway is ready before any count comes, so a script that reads `smg_policy_hosts` there waits for it with `until` first.

## What is not supported yet

A second replica, `controller.copies` and `controller.dial` are refused by name.
A held `send`, `until.report_read`, `health` and `spec` are refused under `controller`: the controller, not the gateway, holds requests, reads the load, probes workers' health and watches the spec file.
