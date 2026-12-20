# API review approval

PRs that touch an API surface notify and request review from `hello-alexmcc`,
`slin1237`, and `CatherineSue`. The **API review approval** check requires at
least one of these reviewers, excluding the PR author, to approve the current
head commit. An ordinary review comment is not approval. A new commit needs a
new approval; a dismissed approval or a later request for changes no longer
counts. Existing repository review requirements still apply independently.

Detection is deliberately conservative: it monitors HTTP protocol types,
routes, handlers, gateway configuration and CLI, gRPC schemas and servicers,
WIT plugin interfaces, client SDKs, language bindings, and the approval workflow itself. Renames check
both paths, and deletions count. Tests and documentation alone do not normally
trigger it. This is path-based detection, not a semantic compatibility check:
use the `api-change` label for API behavior changes outside the monitored paths.
An incomplete file listing also requires review rather than silently passing.
The paths are defined in `scripts/api_review.cjs`.

The first API evaluation posts one notification comment. Outstanding review
requests are preserved, and a reviewer who has already reviewed the current
commit is not requested again on every event. The check details show the
current commit and qualifying approvals. Notification failures appear as workflow
warnings and in the check summary; they do not override the approval verdict.
PRs without an API change receive a
passing check without notifications.

## Operation

`API Review Events` relays PR and review events without checking out or running
PR code. `API Review Approval` runs trusted default-branch code, reads PR data
through GitHub's API, and writes the check on the current PR head. Its jobs are
serialized per head commit, including manual reevaluations. If open PRs share
a head commit, all API approvals required by those PRs must be satisfied: a
passing check on a non-API PR must not overwrite an API PR's failure on the
same commit. Fork runs with missing PR
metadata are resolved by matching open PR heads by commit or source branch. No PR
artifacts or caches are consumed by the privileged workflow.

Both workflows must first be merged into the default branch. Then add
**API review approval** (GitHub Actions) to the repository ruleset's required
status checks, and create the `api-change` label for manual API review requests.
This PR does not change repository settings. As with other
Actions checks, workflow changes require trusted review; a check name alone
is not an independent authorization boundary against writable workflows.

To recover from an API outage or an event that could not be resolved, dispatch
`API Review Approval` from the default branch with the PR number. It always
reads current files, reviews and head SHA; it does not reuse an old approval
result. First-time fork contributors may need the usual workflow-run approval.
