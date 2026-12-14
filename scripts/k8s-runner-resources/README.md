# ARC (Actions Runner Controller) Deployment Guide

This directory configures repository and organization runner scale sets for `smg-project`.
The shared ARC controller and listeners run in `org-actions-runner`. Runner scale-set
objects, credentials, and runner pods run in `actions-runner-system`.

The controller and runner scale-set charts are pinned to `0.14.2`. The runner
image is `fra.ocir.io/idqj093njucb/action-runner:2.337.0` for the runner and, where
present, the `init-dind-externals` container. Chart versions and the runner software
version are independent.

## Prerequisites

- Kubernetes cluster v1.28 or newer
- `kubectl` configured with cluster access
- Helm v3
- Organization-owner access to install and authorize the GitHub App

## 1. Create and install a GitHub App

Create a GitHub App under the `smg-project` organization with webhooks disabled.
Grant only the permissions required by ARC:

- Repository permissions:
  - **Administration**: Read and write
  - **Metadata**: Read-only
- Organization permissions:
  - **Self-hosted runners**: Read and write

Install the App on `smg-project` and grant it access to the `smg` repository, and to `bellwether`,
whose recording runners (`bellwether-record`) are registered to that repository. Record
the App ID and the installation ID, then generate and securely store a private key.
The installation ID is the final number in the installation settings URL:

```text
https://github.com/organizations/smg-project/settings/installations/<installation-id>
```

See GitHub's [ARC authentication documentation](https://docs.github.com/en/actions/how-tos/manage-runners/use-actions-runner-controller/authenticate-to-the-api)
for the authoritative permission list.

## 1a. No API keys in the runner container

Keep API keys out of every runner container. Any pull request that reaches a
runner can read keys in its environment.

The keys the automated reviews and the scheduled Claude workflows use stay in
the Kubernetes secrets (`openai-api-key`, `anthropic-api-key`) and are mounted only into the
`ai-key-proxy` sidecar of `runner-values-cpu.yaml` and `runner-values-review.yaml`: an nginx container that listens on
`127.0.0.1:8787`, pod-local, and puts the real key on each request it forwards to
`api.anthropic.com`, `api.openai.com`, or `api.x.ai`. The workflows point Claude (`ANTHROPIC_BASE_URL`) and the
Codex action (`responses-api-endpoint`) at it with placeholder keys. A separate container's
environment and memory are unreadable from the runner container, so nothing a job runs can print a
key; what a job can do is spend through the proxy, which the keys' spend caps bound. Rotating a key is
`kubectl create secret ... --dry-run=client -o yaml | kubectl apply -f -` on the secret and a roll of the
runner pods. A live set whose runner container carries a key, or runs privileged (only the `dind`
sidecar may), has drifted from these values. [Reconcile the live values](#reconcile-live-values-before-upgrading)
before applying a correction.

Vendor E2E uses the same pod-local proxy with public placeholder keys. Its gateway worker roots are
`http://127.0.0.1:8787/openai`, `/anthropic`, or `/xai` without a trailing slash or `/v1`;
an OpenAI SDK that calls the provider directly uses `/openai/v1` (or `/xai/v1`). The OpenAI
location forwards WebSocket Upgrade/Connection for Realtime as well as HTTP and SSE. These URLs
apply only inside a CPU runner pod with this sidecar; bare-metal/GPU Docker jobs do not acquire
access to this loopback endpoint by setting an environment variable.

The proposed xAI route reads only `XAI_API_KEY` from the optional sidecar Secret reference
`xai-api-key`. This does not assert that the Secret exists in a cluster. If it is unavailable, the
proxy still starts for the existing providers and `/xai/` returns 503 without contacting xAI;
the required xAI tests remain failing. An authorized deployment must confirm or bind the approved
credential in `actions-runner-system`, apply the reviewed CPU values, roll affected runner pods in
an approved window, and verify HTTP/SSE and a Realtime WebSocket handshake through the deployed
sidecar. Source changes or `/healthz` alone do not prove that rollout, credential availability,
provider quality, or successful paid tests. No raw key belongs in workflow/job environment values.

The same sidecar holds the private key of the **SMG Codex Review** GitHub App (secret
`codex-github-app` with `app-id`, `installation-id` and `private-key`, the key in PKCS#8 form:
`openssl pkcs8 -topk8 -nocrypt -in downloaded.pem`) and mints one-hour installation tokens for it
on `POST http://127.0.0.1:8787/github/app-token`, which the Codex workflow's post job uses to post
as `smg-codex-review[bot]`. The endpoint requires the calling job's GitHub Actions OIDC token
(audience `ai-key-proxy`), checked against GitHub's signing keys and pinned to this repository and
the Codex workflow file, so a fork's run, which gets no OIDC token, or another workflow's job on
the same pod cannot mint. The key never leaves the pod; a job sees only the token. To rotate it,
generate a new key on the App's settings page, replace the secret, and roll the runner set.

## 2. Create or update the Kubernetes secret

Never paste credentials into `archived/arc-secret-template.yaml` or commit a private key.
Create the secret directly from the values and PEM file instead:

```bash
kubectl create namespace actions-runner-system --dry-run=client -o yaml \
  | kubectl apply -f -

kubectl create secret generic github-arc-secret \
  --namespace actions-runner-system \
  --from-literal=github_app_id='<app-id>' \
  --from-literal=github_app_installation_id='<installation-id>' \
  --from-file=github_app_private_key='<path-to-private-key.pem>' \
  --dry-run=client -o yaml \
  | kubectl apply -f -
```

The archived `arc-secret-template.yaml` contains placeholders only and is retained
for schema/reference purposes.

## 3. Install or upgrade the shared controller

For an existing installation, review GitHub's [ARC upgrade procedure](https://docs.github.com/en/actions/how-tos/manage-runners/use-actions-runner-controller/deploy-runner-scale-sets#upgrading-arc)
before changing chart versions. [Helm does not upgrade existing CRDs](https://helm.sh/docs/chart_best_practices/custom_resource_definitions/#some-caveats-and-explanations),
so matching chart versions alone do not ensure that the installed schema is current.

```bash
helm upgrade --install arc \
  --namespace org-actions-runner \
  --create-namespace \
  --version 0.14.2 \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set-controller
```

Verify the controller:

```bash
kubectl get pods \
  --namespace org-actions-runner \
  -l app.kubernetes.io/part-of=gha-rs-controller
```

### Check the EphemeralRunnerSet schema

ARC `0.14.x` needs `EphemeralRunnerSet.status.phase` to track outdated runner sets.
An older CRD can discard this field even when the controller upgrade succeeded,
producing `unknown field "status.phase"` warnings and preventing outdated sets from
retiring normally. Check that the field type is `string`:

```bash
kubectl get crd ephemeralrunnersets.actions.github.com \
  -o jsonpath='{.spec.versions[?(@.name=="v1alpha1")].schema.openAPIV3Schema.properties.status.properties.phase.type}{"\n"}'
```

If the field is missing on an existing `0.14.1` or `0.14.2` installation, the
following additive repair restores the field from the upstream schema without
deleting runner resources. It is a repair for this specific schema drift, not a
replacement for the full CRD upgrade procedure when changing ARC versions.

```bash
kubectl get crd ephemeralrunnersets.actions.github.com -o yaml \
  > /tmp/ephemeralrunnersets-crd-before.yaml

kubectl patch crd ephemeralrunnersets.actions.github.com \
  --type=json --dry-run=server \
  --patch-file scripts/k8s-runner-resources/ephemeralrunnersets-phase.patch.json

# Apply only after the dry run succeeds, then repeat the field check above.
kubectl patch crd ephemeralrunnersets.actions.github.com \
  --type=json \
  --patch-file scripts/k8s-runner-resources/ephemeralrunnersets-phase.patch.json
```

## 4. Install or upgrade runner scale sets

### Reconcile live values before upgrading

Each [organization overlay](#install-idle-alongside-the-repository-sets) changes only
registration and scaling. The five installs used the matching repository release's
live values to preserve its pod template.

Before running `helm upgrade` from these files, compare the target release's
`helm get values` output with the proposed values. Reconcile these differences from
`main` first.

- The live `k8s-runner-cpu` and `k8s-runner-review` releases include `nodeAffinity`.
  The files omit it and specify different `cpu` and `memory` settings.
- For `4-gpu-h100`, check three `env` entries read from Secrets via
  `valueFrom.secretKeyRef`, one literal `env` entry, `dnsConfig.options` and a
  different `maxRunners`.

### Repository releases

Each set uses the shared controller service account in `org-actions-runner`.
Install the required scale sets into `actions-runner-system`.

The three accelerator scale sets share `runner-values-gpu-base.yaml` (the pod template:
the init containers, the volumes, the node selector and tolerations); each
`runner-values-<set>.yaml` is an overlay with the scale-set name, the runner bounds and the
runner container, and Helm reads the base first, then the overlay. Helm replaces lists whole
when it merges values files, which is why the whole runner container sits in the overlay.
`check-runner-values.sh --against <rev>` renders SMG sets with known pod templates.
It compares existing sets byte for byte with `<rev>` and reports new sets separately.
Set `CHART=<path>` to render from a local chart archive.

```bash
helm upgrade --install k8s-runner-cpu \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-cpu.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set

helm upgrade --install 1-gpu-h100 \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-gpu-base.yaml \
  -f scripts/k8s-runner-resources/runner-values-1-gpu-h100.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set

helm upgrade --install 2-gpu-h100 \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-gpu-base.yaml \
  -f scripts/k8s-runner-resources/runner-values-2-gpu-h100.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set

helm upgrade --install 4-gpu-h100 \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-gpu-base.yaml \
  -f scripts/k8s-runner-resources/runner-values-4-gpu-h100.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set
```

`k8s-runner-review` separates reviews from test jobs. On 2026-11-12 a review waited
52 minutes for a CPU runner and worked for three. The next push cancelled reviews
still in the queue. Both review workflows now [use the organization set](#switch-workflows).

`runner-values-review.yaml` keeps four runners warm. Its pods use neither Docker nor
privileged containers. They run the CPU set's key proxy without the xAI key.
`scripts/tests/test_runner_values_policy.py` checks that both proxies stay in sync.

```bash
helm upgrade --install k8s-runner-review \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-review.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set
```

`bellwether-record` runs bellwether's `record` workflow, one job per checkpoint group. It is registered to the
`bellwether` repository alone, so no organization runner group is involved. Its pods have 8 CPU, 64 GiB and a
40 GiB disk request, with no docker and no credentials, since the repository is public. They prefer CPU-only nodes
and overflow onto the tainted nodes the values file tolerates.

```bash
helm upgrade --install bellwether-record \
  --namespace actions-runner-system \
  --create-namespace \
  --version 0.14.2 \
  -f scripts/k8s-runner-resources/runner-values-bellwether-record.yaml \
  oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set
```

## 5. Verify

```bash
# Scale-set objects and runner pods
kubectl get autoscalingrunnersets,pods --namespace actions-runner-system

# Listener pods managed by the shared controller
kubectl get pods \
  --namespace org-actions-runner \
  -l actions.github.com/scale-set-name
```

Each scale set should have a listener pod in `Running` state. Runner pods are created
on demand when a workflow uses the corresponding `runnerScaleSetName` as its
`runs-on` label.

## Move to organization-level runner scale sets

If a group admits public and private repositories, one pool serves both.
**A job from a public repository's pull request runs on the same nodes as a private
repository's job.** GPU jobs share the host network and model cache and inherit the
model download credential. CPU and review jobs can use the local API proxy.

As of 2026-12-13, all five [organization releases](#switch-workflows) are installed
beside their repository sets. They share the existing `smg-cpu` runner group with
`smg-org-runner-cpu`. Jobs from `smg` ran on both `smg-org-ci-cpu` and `smg-org-review`,
confirming that the group admits this repository.

The `smg-org-runner-cpu` overlay records the observed registration and bounds (2 / 10).
The render check skips it because its live pod template is unverified.

### Check runner group access

A runner group must exist before you install a set that names it.
A group serving the public `smg` repository must allow public repositories.
See [GitHub's runner group access policies](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/manage-access).

Repository access covers every set in the group. Check which repositories
`smg-cpu` admits before granting access to its CPU, review and GPU sets.
Use separate groups when repositories should reach different sets. An organization
owner can create them under **smg-project → Settings → Actions → Runner groups**.
Grant access there, then change `runnerGroup` in the corresponding overlays.

### Install idle alongside the repository sets

All five sets started with `minRunners: 0`. Each had a listener and held no runner
pod or GPU while idle. For a fresh installation, use a copy of the overlay with
that minimum, including for reviews.

Use the live values of the matching repository release as the base. For example,
the two-GPU installation used this order from the repository root.

```bash
chart=oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set
helm get values 2-gpu-h100 --namespace actions-runner-system -o yaml \
  | helm install smg-org-2-gpu-h100 "$chart" --namespace actions-runner-system --version 0.14.2 \
      -f - -f scripts/k8s-runner-resources/runner-values-smg-org-2-gpu-h100.yaml
```

Supply `githubConfigUrl`, `runnerGroup`, `runnerScaleSetName` and `minRunners` in a
YAML values file. Keep any `maxRunners` override there too. Chart `0.14.2` compares
the bounds and rejects an integer from `--set` paired with a number from YAML.

[Verify the listeners](#5-verify). Once `WORKFLOW_REF` includes the updated
`scripts/ci_node_health.py`, [deploy and test the hourly trigger](#deploy-the-hourly-trigger).
Check that the snapshot lists all ten sets below and that the health workflow succeeds.
If the trigger fails, restore its previous manifest.

### Switch workflows

| Repository release | Organization release and `runs-on` label | Repository variable | Workflow examples |
|---|---|---|---|
| `k8s-runner-review` | `smg-org-review` | `SMG_RUNNER_REVIEW` | `claude-code-review.yml`, `codex-code-review.yml` |
| `k8s-runner-cpu` | `smg-org-ci-cpu` | `SMG_RUNNER_CPU` | `ci-node-health.yml`, `pr-test-rust.yml` |
| `1-gpu-h100` | `smg-org-1-gpu-h100` | `SMG_RUNNER_GPU_1` | `pr-test-rust.yml` |
| `2-gpu-h100` | `smg-org-2-gpu-h100` | `SMG_RUNNER_GPU_2` | `pr-test-rust.yml` |
| `4-gpu-h100` | `smg-org-4-gpu-h100` | `SMG_RUNNER_GPU_4` | `pr-test-rust.yml`, `nightly-pd.yml` |

Reviews have switched. `SMG_RUNNER_REVIEW` now selects `smg-org-review` with
`minRunners: 4`. Unsetting it sends reviews to `k8s-runner-cpu`.

Switch one set at a time. Record the previous variable value or its absence.
At the switch, raise `minRunners` in the overlay and apply it over the organization
release's own [reconciled values](#reconcile-live-values-before-upgrading).
Verify the runners, then set the repository variable to the organization label.

Check that a new job leaves the queue, runs on the expected set and passes.
For `SMG_RUNNER_GPU_2`, check `e2e-2gpu-pd` in `pr-test-rust.yml`.
For `SMG_RUNNER_CPU`, check the health workflow.

`nightly-bfcl.yml` and `nightly-tau2.yml` select `matrix.runner`. Both matrices
still name `4-gpu-h100` directly. Before retiring that set, update their H100
entries to read `SMG_RUNNER_GPU_4` with `4-gpu-h100` as the fallback.
Leave the `blackwell` entries unchanged.

### Roll back or retire a set

To roll back, restore the previous variable value or delete it if previously unset.
Keep both sets available until queued and running jobs finish. Only then return the
unused organization set to zero or uninstall it.

Retire a repository release only when nothing selects it and its jobs have drained.
Save its live values securely before uninstalling. To restore it, reinstall with
the saved YAML via `-f` and verify the listener before restoring the variable.

## Maintaining the runner image

Mirror the [official GitHub Actions runner image](https://github.com/actions/runner/pkgs/container/actions-runner)
to OCIR by pulling, tagging, and pushing it. The official image includes the
startup scripts, container hooks, Docker client, and runner user/group settings
used by these pools, so no custom build is needed. These pools use Linux amd64.

With access to the destination OCIR repository:

```bash
docker pull --platform linux/amd64 ghcr.io/actions/actions-runner:2.337.0

docker tag ghcr.io/actions/actions-runner:2.337.0 \
  fra.ocir.io/idqj093njucb/action-runner:2.337.0

docker run --rm --platform linux/amd64 --network none \
  --entrypoint /home/runner/bin/Runner.Listener \
  fra.ocir.io/idqj093njucb/action-runner:2.337.0 --version

# After the version check reports 2.337.0:
docker push fra.ocir.io/idqj093njucb/action-runner:2.337.0
```

After publishing a new runner image, update the three GPU overlays, the GPU base
and the CPU, review and recording values. The organization overlays inherit the image.
[Reconcile live values](#reconcile-live-values-before-upgrading) before upgrading an
installed release. Use the [repository files](#repository-releases) in order and
append the matching overlay for an organization set. For `smg-org-runner-cpu`,
use verified live values as the base.

If runners report `Runner version ... is deprecated and cannot receive messages`,
refresh the image and redeploy the scale sets. If GPU pods remain pending despite
free GPUs, also inspect Volcano PodGroups and outdated EphemeralRunners:

```bash
kubectl get podgroups.scheduling.volcano.sh,ephemeralrunners,pods \
  --namespace actions-runner-system
```

PodGroups left by outdated runners can reserve queue capacity after their pods
are gone. Repair the schema and update the image first. Any remaining cleanup
must be limited to the affected scale sets and to outdated owners with no pods;
retain reservations for active jobs and other workloads.

## Uninstalling

Remove scale sets before removing the shared controller:

```bash
helm uninstall <runner-set-name> --namespace actions-runner-system
helm uninstall arc --namespace org-actions-runner
```

Do not uninstall the shared controller until every runner scale set that uses it has
been removed.

## Archived manifests

Inactive scale-set values and deprecated `actions.summerwind.dev` resources are in
[`archived/`](archived/README.md). They are retained only for historical recovery
and must not be applied alongside the active runner scale sets.

## CI node health monitor

[`ci-node-health-trigger.yaml`](ci-node-health-trigger.yaml) dispatches
`.github/workflows/ci-node-health.yml` at minute 17 of every hour (UTC) from a Kubernetes
CronJob in `actions-runner-system`. GitHub's native schedule is disabled to avoid duplicate
checks; the workflow can still be dispatched manually, including with `dry_run: true`.
The workflow runs `scripts/ci_node_health.py` on `SMG_RUNNER_CPU` (default `k8s-runner-cpu`).
It reads Prometheus (node-problem-detector, DCGM, node-exporter,
kube-state-metrics) over the ClusterIP and the GitHub Actions API, and keeps **one GitHub
issue per active problem** under the `ci-node-health` label. The workflow itself needs no
kubeconfig and no secret beyond `GITHUB_TOKEN`. Queue waits and starvation cover both
sets of H100 labels for jobs in `smg`.

The [migration table](#switch-workflows) lists the five
repository pools and their organization counterparts. The trigger counts Failed
runners in all ten pools. It includes up to three examples per repository pool.
Shared pools report counts only, so private job errors stay out of public issues.
The monitor reports `Failed runners occupy pool capacity` even when GPUs are free.
It never deletes or patches runner records. A clean snapshot can close the issue
90 minutes after the last failure if it covers every affected pool.

The trigger's `checked_at` records when it counted the runners. The monitor uses
that time for runner failures, even when dispatch is delayed. A snapshot changes a pool
only if collected after the newest time an open or recently closed runner issue records
for that pool. The open issue then records the snapshot's time for those pools, also while
its report stays unchanged. An issue from the earlier monitor counts its last report as
that time for the four original pools.

During the rollout, the old trigger still reports the three repository GPU pools
and `k8s-runner-cpu`. A clean legacy snapshot drops recovered pools after 90 minutes
and keeps unchecked pools in the issue. The job summary lists every unchecked pool.

The trigger has a dedicated service account with only `list` permission on
`EphemeralRunners` in `actions-runner-system`. Each repository example contains a name,
reason and bounded error message. The trigger never forwards raw runner objects or JIT
configuration. A failed read or snapshot older than two hours raises
`Monitor cannot read runner status` and cannot clear an existing Failed-runner alert.
A manual dispatch without a snapshot skips the runner-status check and preserves
its existing issues.

- Slack: `/github subscribe smg-project/smg issues +label:"ci-node-health"` in the channel.
  Only "opened" and "closed" reach Slack; body updates while a problem persists do not.
- Acknowledge a known problem (for example a deliberate cordon) by assigning the issue to
  yourself and leaving it open. The monitor closes it once all affected nodes are clear
  and 90 minutes have passed since the last finding.
- `GPU XID error` issues never auto-close and keep every node they listed. A quiet check
  leaves the last GPU report visible. Close the issue after looking at each GPU.
- Prometheus queries share two minutes of request time in the ten-minute workflow.
  Each query gets at most 30 seconds. Failed requests count toward the limit.
  GitHub reads leave the remaining time available for the departure lookup.
- The job summary shows queue waits and a fleet table with readiness, GPUs, NPD, disk,
  runner pods and 24 h XID and OOM counts. The table and alerts share Ready and disk
  readings. Ready shows `-` for a missing reading and `NO` for an explicit zero.
- If a fleet query fails or returns a malformed sample, the run fails and the summary
  lists errors by column in place of the table. A table failure alone opens no
  Prometheus issue.
- If a node check fails, the run fails and `Monitor cannot reach Prometheus` names the
  failed check. The monitor keeps findings from every successful query and leaves alerts
  for skipped checks open.
- If an issue write fails, the monitor still writes the other checks' issues, then fails
  the run.
- Dry run from a laptop:
  `kubectl port-forward -n monitoring svc/prometheus-kube-prometheus-prometheus 19090:9090 &`
  then `GITHUB_TOKEN=$(gh auth token) python3 scripts/ci_node_health.py --dry-run --repo smg-project/smg --prom-url http://127.0.0.1:19090`.

### Deploy the hourly trigger

The trigger retains the existing `ruby:3.3-slim` image and uses its bundled JSON, HTTP,
OpenSSL and time libraries. It installs no packages at runtime. The Python health check
remains in the GitHub workflow. The CronJob reads the
existing `github-arc-secret` (App ID, installation ID, and private key), and its Kubernetes
service-account token to list runner status. The App **and its installation** must grant
**Actions: Read and write** on
`smg-project/smg`, in addition to the ARC permissions above. It creates a short-lived
installation token limited to the `smg` repository and Actions write permission, dispatches
the workflow, and revokes the token. No personal access token is needed. The App private key
is mounted read-only; neither it nor the generated token is printed in logs.

Before applying this trigger, confirm that `scripts/ci_node_health.py` at
`WORKFLOW_REF` accepts all ten pools. The default is `main`. For validation
before merge, set `WORKFLOW_REF` in the manifest to the branch with the updated
monitor. Restore `main` after merging, before deleting the branch.

With `kubectl` pointed at the CI runner cluster:

```bash
kubectl apply --dry-run=server -f scripts/k8s-runner-resources/ci-node-health-trigger.yaml
kubectl apply -f scripts/k8s-runner-resources/ci-node-health-trigger.yaml
kubectl get cronjob ci-node-health-trigger -n actions-runner-system
```

To test without changing health issues, create a one-off Job with `DRY_RUN=true`:

```bash
kubectl create job ci-node-health-trigger-test \
  --from=cronjob/ci-node-health-trigger -n actions-runner-system \
  --dry-run=client -o yaml \
  | kubectl set env --local -f - DRY_RUN=true -o yaml \
  | kubectl create -f -
kubectl logs -f job/ci-node-health-trigger-test -n actions-runner-system
kubectl delete job ci-node-health-trigger-test -n actions-runner-system
```

The dispatch log links to the GitHub run; verify that run also completes successfully.
Kubernetes Job success confirms dispatch and token revocation, not workflow completion.
The trigger does not retry failed requests, since an ambiguous response may mean GitHub
already accepted the dispatch. Failed Jobs are retained for inspection. To pause dispatches:

```bash
kubectl patch cronjob ci-node-health-trigger -n actions-runner-system \
  --type=merge -p '{"spec":{"suspend":true}}'
```

### Checks

One issue per check, never per node; the issue body lists the affected nodes.

| Sev | Check | Fires when |
|---|---|---|
| CRIT | H100 node not Ready | `Ready` condition is not `True` |
| CRIT | NPD hardware condition | any of `GpuEcc`, `GpuRowRemap`, `GpuBus`, `GpuCount`, `RdmaLink`, `RdmaLinkFlapping`, `RdmaWpaAuth`, `RdmaRttcc`, `KernelDeadlock`, `ReadonlyFilesystem` is `True` (node-problem-detector never cordons on its own) |
| CRIT | GPU XID error | `DCGM_FI_DEV_XID_ERRORS` changed in the last hour (closed by a human) |
| CRIT | GPU row-remap failure | `DCGM_FI_DEV_ROW_REMAP_FAILURE > 0` |
| CRIT | Node disk over 85% | root (runner emptyDirs, dind) or `/raid` (model cache) |
| CRIT | GPU runner label starved | an H100 job queued over 60 min in any unfinished run |
| CRIT | Monitor cannot reach Prometheus | H100 discovery fails or finds no nodes, or a node check fails |
| WARN | H100 node cordoned | unschedulable for over 2 h |
| WARN | GPU jobs waiting for runners | median H100 queue wait over 30 min in the last 2 h |
| WARN | GPU memory held by no pod | over 2 GiB allocated with no pod attached at 28 or more of the last 30 one-minute checks |
| WARN | GPU over 85C | for 15 min |
| WARN | Workflow runs queued over 24h | runs that will never be picked up |

### A queued job left behind when a scale set drains to zero

`GPU runner label starved` with one job queued, no registered runner for its
label and every pool idle is a known shape, not a lost runner: a matrix's jobs
for the label were all served, the scale set scaled to zero, and one job was
still queued at that moment. It stays queued until the next job for the label
arrives, because the scale-up is driven by job arrival and a job already in the
queue does not bring a runner back by itself. In fourteen days of this
repository's records (2026-10-20 to 2026-11-03) the single-GPU set did this
thirteen times, always in a quiet period, with waits of 45 minutes to 22 hours
46 minutes; twelve of the thirteen jobs were picked up 13 to 19 seconds after
the next matrix's jobs were created, before any of those jobs. Every case ran
with the set's floor at zero.

- Confirm it: `kubectl get autoscalingrunnersets -n actions-runner-system`
  (current and desired runners of the set), the repository's runner list for the
  label (the scale set's ephemeral runners carry no labels in the API; group
  them by name prefix), and the listener pod's log around the wave's last job
  completion and around the queued job's request id.
- Unstick it: raise the set's floor until the queued job is picked up (a runner
  pod can take more than a minute to register), then restore the overlay's
  value; the queued job is handed to the first runner that registers. Do not
  cancel and re-run the workflow run: a queued job cannot be re-run on its own,
  a whole-run re-run restarts every job, and the run's record is lost.

  ```bash
  kubectl patch autoscalingrunnerset <set> -n actions-runner-system \
    --type=merge -p '{"spec":{"minRunners":1}}'
  ```

- Keep `minRunners` at least 1 on sets receiving jobs. This prevents a drain to
  zero and avoids a cold start. An idle organization set can stay at zero until
  the [switch](#switch-workflows).

  Compare the live minimum and Helm's stored values with the overlay. A temporary
  patch changes only the live object. One set had a live minimum of zero while
  its file specified four.

  ```bash
  kubectl get autoscalingrunnerset <set> -n actions-runner-system \
    -o jsonpath='{.spec.minRunners}'
  helm get values <release> -n actions-runner-system
  ```

- Upstream: the listener log at the wave's last completion and at the moment the
  left-behind job is finally assigned is the evidence a report to the
  controller's project needs.

### Noise rules

- NPD plugin timeouts were frequent and cleared on their own. An `Unknown` condition neither opens
  nor clears an issue. The fleet table counts it. Recovery requires an explicit
  `False` for every monitored condition.
- An issue opens on the first sighting and is edited in place while the problem persists,
  which the Slack app does not relay.
- A state issue can close 90 minutes after the last finding if every affected scope is clear.
  An empty result cannot establish recovery. The summary names open state alerts that
  lack measurements on discovered nodes.
- Each check needs complete readings for that node to confirm recovery. Disk checks
  need both `/` and `/raid`. GPU checks need GPUs 0 through 7.
  A single failing reading still triggers an alert.
- For time windows, recovery requires a finite reading less than a minute old at
  each one-minute step and at query time. The memory check counts readings even
  while a pod owns the GPU.
- Eight GPUs identify an H100 node here. If a node on an open alert reports another
  capacity or an unreadable value, it still counts as present and raises `monitor_blind`.
  Other hardware stays outside the H100 checks.
- Losing a GPU can hide a node from the 8-GPU inventory. Any node check reading or
  current fleet measurement rules out departure. The 24 h XID and OOM counts can
  outlive a node.
- A failure outside the inventory updates only a matching open alert. A missing node
  name prevents that check from clearing any alerts. A malformed reading raises
  `monitor_blind` for affected checks and leaves valid findings intact.
- To confirm a departure, `kube_node_info` must list every discovered H100 node and omit
  the missing node. Otherwise the alert stays open. The summary distinguishes a failed
  query, an incomplete inventory and conflicting readings. A query error also fails the run.
- The monitor reads issue state after the last Prometheus query. Closing an XID issue
  during collection acknowledges only the previous report. If an operator closes an
  issue during an update, the monitor restores that report and opens a new issue
  for unacknowledged findings.
- Add operator notes after the hidden issue marker. Updates and automatic closures
  preserve that text. A quiet XID update changes only the marker in the body.
- XID issues get at most one comment per 24 h. A quiet check clears reopen suppression
  only for nodes it checked, even when other nodes repeat acknowledged events.
- Closing an XID issue within an hour of the last finding gives nodes still firing
  an hour of grace. An unchecked node's grace ends one hour after its own last finding.
  No grace period starts after closure. Closing an older report cannot restart that hour.
- Kernel OOM kills appear in the job summary only: container-limit OOMs match too.
- The GitHub side reads one page of recent runs (capped at 40 for wait statistics) plus one
  page each of queued and in-progress runs for starvation, with one jobs page per run: normally
  well under 80 API requests per run, about 245 in the worst case.
