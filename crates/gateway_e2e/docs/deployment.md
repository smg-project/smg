# The controller bed

A cell that states `controller` runs Grand Central as a controller of its own.
Its gateways follow that controller and place no request by themselves while it answers.

## What starts, in order

1. The mock workers, as in every cell.
2. The leading replica, named by the first entry of `controller.replicas`.
   It reads the cell's `spec.yaml` and watches a manifest of the workers, `workers.json` in the run folder.
   Its file discovery reconciles the manifest at startup and on every `join`, `leave` or `replace` step.
   It reads each worker's load every 100 ms over HTTP.
3. Each gateway of `gateways`, in order, with `--grand-central-address` and the same spec file.
   It is given no worker and reads no load: it follows the controller's worker list.

The bed is up once the controller answers ready and each gateway lists every worker as healthy.
The cell's first request may go out at once: no step waits for a load report.
A `send` names its gateway with `via` (unwritten, the first), and a `metric` names a gateway, the leader or `each` gateway with `of`.

## What is not supported yet

A second replica, `controller.copies` and `controller.dial` are refused by name.
A held `send`, `until.report_read` and `spec` are refused under `controller`: the controller, not the gateway, holds requests, reads the load and watches the spec file.
