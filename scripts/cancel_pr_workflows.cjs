// Cancel active head-branch runs when an internal pull request closes.
const ACTIVE_STATUSES = ['requested', 'pending', 'waiting', 'queued', 'in_progress'];
const SCAN_STATUSES = [...ACTIVE_STATUSES, 'queued', 'in_progress'];
const PR_EVENTS = new Set(['pull_request', 'pull_request_review']);
const IGNORED_WORKFLOWS = new Set([
  '.github/workflows/cancel-pr-workflows.yml',
  '.github/workflows/api-review-events.yml', // Must finish on `closed` for API Review Approval.
]);
const MAX_PAGES = 5, MAX_ATTEMPTS = 3, PER_PAGE = 100;

function matchesPullRequest(run, prNumber, headSha, openPeers, openPeerNumbers, openPeerShas) {
  const pulls = Array.isArray(run.pull_requests) ? run.pull_requests : [];
  if (pulls.some(pull => openPeerNumbers.has(pull.number))) return false;
  if (openPeerShas.has(run.head_sha)) return false;
  if (pulls.length > 0) return pulls.some(pull => pull.number === prNumber);
  return openPeers.length === 0 || run.head_sha === headSha;
}

module.exports = async function cancelPrWorkflows({github, context, core}) {
  const info = message => core?.info?.(message);
  const pr = context.payload?.pull_request;
  if (context.eventName !== 'pull_request' || context.payload?.action !== 'closed' || !pr) return [];
  const repo = context.repo;
  const repoFullName = `${repo.owner}/${repo.repo}`;
  if (pr.head?.repo?.full_name !== repoFullName) return [];
  const {ref: headRef, sha: headSha} = pr.head;
  const prNumber = pr.number;
  if (!headRef || !Number.isSafeInteger(prNumber)) return [];

  const {data: current} = await github.rest.pulls.get({...repo, pull_number: prNumber});
  if (current.state !== 'closed') { info(`PR #${prNumber} is ${current.state}; skipping.`); return []; }
  let reopened = false;
  try {
    const openPulls = await github.paginate(github.rest.pulls.list,
      {...repo, state: 'open', head: `${repo.owner}:${headRef}`, per_page: PER_PAGE});
    if (openPulls.some(open => open.number === prNumber)) {
      const {data: recheck} = await github.rest.pulls.get({...repo, pull_number: prNumber});
      if (recheck.state !== 'closed') { reopened = true; info(`PR #${prNumber} reopened; skipping.`); return []; }
    }
    const closedAt = Date.parse(pr.closed_at || current.closed_at);
    const openPeers = openPulls.filter(open => open.number !== prNumber);
    const openPeerNumbers = new Set(openPeers.map(open => open.number));
    const openPeerShas = new Set(openPeers.map(open => open.head?.sha).filter(Boolean));
    const seen = new Set(), targets = [];
    for (const status of SCAN_STATUSES) {
      let stable = false;
      for (let attempt = 0; attempt < MAX_ATTEMPTS && !stable; attempt++) {
        let expectedTotal = null;
        stable = true;
        for (let page = 1; page <= MAX_PAGES; page++) {
          const {data} = await github.rest.actions.listWorkflowRunsForRepo(
            {...repo, branch: headRef, status, per_page: PER_PAGE, page});
          if (typeof data.total_count === 'number') {
            if (page === 1) expectedTotal = data.total_count;
            else if (data.total_count !== expectedTotal) { stable = false; break; }
          }
          const batch = data.workflow_runs || [];
          for (const run of batch) {
            if (seen.has(run.id)) continue;
            seen.add(run.id);
            if (run.id === context.runId || !ACTIVE_STATUSES.includes(run.status) ||
                !PR_EVENTS.has(run.event) || IGNORED_WORKFLOWS.has(run.path) ||
                run.head_repository?.full_name !== repoFullName ||
                (Number.isFinite(closedAt) && Date.parse(run.created_at) > closedAt)) continue;
            if (matchesPullRequest(run, prNumber, headSha, openPeers, openPeerNumbers, openPeerShas)) {
              targets.push(run);
            }
          }
          if (batch.length < PER_PAGE) break;
          if (page === MAX_PAGES && (expectedTotal === null || expectedTotal > MAX_PAGES * PER_PAGE)) {
            core.setFailed(`Active '${status}' run scan truncated at ${MAX_PAGES * PER_PAGE} runs on ${headRef}.`);
          }
        }
      }
      if (!stable) core.setFailed(`Active '${status}' run count kept changing on ${headRef}.`);
    }

    const cancelled = [];
    for (const run of targets) {
      try {
        await github.rest.actions.cancelWorkflowRun({...repo, run_id: run.id});
        cancelled.push(run.id);
        info(`Cancelled run ${run.id} (${run.name || run.path}, ${run.status}).`);
      } catch (error) {
        if (error.status === 409 || error.status === 422) {
          const latest = await github.rest.actions.getWorkflowRun({...repo, run_id: run.id}).catch(() => null);
          if (latest?.data?.status === 'completed') { info(`Run ${run.id} completed (${error.status}).`); continue; }
        }
        core.setFailed(`Failed to cancel run ${run.id}: ${error.message}`);
      }
    }
    info(`PR #${prNumber} closed: cancelled ${cancelled.length} workflow run(s) on ${headRef}.`);
    return cancelled;
  } finally {
    if (!reopened) {
      const latest = await github.rest.pulls.get({...repo, pull_number: prNumber}).catch(error => {
        core.setFailed(`Failed to recheck PR #${prNumber}: ${error.message}`);
        return null;
      });
      if (latest?.data?.state === 'closed') core?.setOutput?.('closed', 'true');
      else if (latest) info(`PR #${prNumber} reopened during scan; leaving review groups alone.`);
    }
  }
};
