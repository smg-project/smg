// Run only from the default branch with write permissions; PR data is never executed.
const REVIEWERS = ['hello-alexmcc', 'slin1237', 'CatherineSue'];
const CHECK = 'API review approval';
const MARKER = '<!-- smg-api-review -->';
const EVENT_WORKFLOW = '.github/workflows/api-review-events.yml';

// Conservative surface detection, not a claim of semantic API compatibility.
function apiPath(path) {
  if (!path) return false;
  if (/\.(proto|wit|wit\.in)$/.test(path)) return true;
  // The approval reads this matcher from main for every base: the Go SDK stays while release/1.16 and 1.17 carry it.
  if (/(^|\/)(tests?|benches|examples)(\/|$)/.test(path) || /(_test\.go|\.md|\.rst)$/.test(path)) return false;
  return /^(crates\/protocols\/src\/|model_gateway\/src\/(endpoints\/|routers\/|admin\/|config\/|cli\/|middleware\/|server(?:\/|\.rs$))|grpc_servicer\/smg_grpc_servicer\/|clients\/(python\/smg_client\/|rust\/src\/|java\/src\/main\/|openapi-gen\/src\/)|bindings\/(python\/src\/|golang\/))/.test(path)
    || ['scripts/api_review.cjs', '.github/workflows/api-review-events.yml', '.github/workflows/api-review-approval.yml'].includes(path);
}

function eligible(author) {
  return REVIEWERS.filter(login => login.toLowerCase() !== author.toLowerCase());
}

function needsReview(pr, files) {
  return files.length !== pr.changed_files || pr.labels.some(label => label.name === 'api-change')
    || files.some(file => apiPath(file.filename) || apiPath(file.previous_filename));
}

function approvals(reviews, author, sha) {
  const latest = new Map();
  for (const review of [...reviews].sort((a, b) => a.id - b.id)) {
    if (['APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'].includes(review.state)) {
      if (review.user?.login) latest.set(review.user.login.toLowerCase(), review);
    }
  }
  return eligible(author).filter(login => {
    const review = latest.get(login.toLowerCase());
    return review?.state === 'APPROVED' && review.commit_id === sha;
  });
}

async function pullNumbers({github, context}) {
  if (context.eventName === 'workflow_dispatch') {
    const number = Number(context.payload.inputs.pull_request);
    if (!Number.isSafeInteger(number) || number < 1) throw new Error('Invalid pull request number');
    return [number];
  }
  const run = context.payload.workflow_run;
  if (run.path !== EVENT_WORKFLOW || !['pull_request', 'pull_request_review'].includes(run.event)) {
    throw new Error('Unexpected event workflow');
  }
  let pulls = run.pull_requests || [];
  if (!pulls.length) {
    // Commit associations can omit open peers once a SHA reaches the default branch.
    const openPulls = await github.paginate(github.rest.pulls.list, {
      ...context.repo, state: 'open', per_page: 100,
    });
    const owner = run.head_repository?.owner?.login;
    pulls = openPulls.filter(pr => pr.head.sha === run.head_sha
      || (owner && run.head_branch && pr.head.ref === run.head_branch
        && pr.head.repo?.owner?.login === owner));
  }
  return [...new Set(pulls.map(pr => pr.number))];
}

async function notifyReviewers(github, repo, pr, reviews) {
  const number = pr.number;
  const comments = await github.paginate(github.rest.issues.listComments, {...repo, issue_number: number, per_page: 100});
  if (!comments.some(comment => comment.user?.login === 'github-actions[bot]'
      && comment.user.type === 'Bot' && (comment.body || '').startsWith(MARKER))) {
    await github.rest.issues.createComment({
      ...repo, issue_number: number,
      body: `${MARKER}\n\n${REVIEWERS.map(login => '@' + login).join(' ')}: this PR touches a monitored API surface or is marked for API review. Please review the interface and compatibility impact explicitly. At least one of you, excluding the PR author, must **Approve** the current commit. Comments alone do not count; a new commit requires a new approval. See the **${CHECK}** check for the current result.`,
    });
  }
  const requested = new Set(pr.requested_reviewers.map(user => user.login.toLowerCase()));
  // Do not request again after someone has already reviewed this commit.
  const reviewed = new Set(reviews.filter(review => review.user?.login && review.commit_id === pr.head.sha && review.state !== 'PENDING')
    .map(review => review.user.login.toLowerCase()));
  const reviewers = eligible(pr.user.login).filter(login => !requested.has(login.toLowerCase()) && !reviewed.has(login.toLowerCase()));
  if (reviewers.length) await github.rest.pulls.requestReviewers({...repo, pull_number: number, reviewers});
}

async function evaluate({github, context, core}, number, expectedHead) {
  const repo = context.repo;
  const {data: pr} = await github.rest.pulls.get({...repo, pull_number: number});
  if (expectedHead && pr.head.sha !== expectedHead) return;
  const sha = pr.head.sha;
  const {data: check} = await github.rest.checks.create({
    ...repo, name: CHECK, head_sha: sha, status: 'in_progress', external_id: `api-review:${sha}`,
  });
  try {
    // Checks belong to commits, not PRs. Evaluate every open PR sharing this
    // head so a passing unrelated diff cannot overwrite a missing approval.
    const targets = pr.state === 'open' ? [pr] : [];
    const openPulls = await github.paginate(github.rest.pulls.list,
      {...repo, state: 'open', per_page: 100});
    for (const other of openPulls) {
      if (other.number === number || other.state !== 'open' || other.head.sha !== sha) continue;
      const {data: peer} = await github.rest.pulls.get({...repo, pull_number: other.number});
      if (peer.state === 'open' && peer.head.sha === sha) targets.push(peer);
    }
    // A close event must not leave a passing check for an unreviewed commit.
    let passed = targets.length > 0;
    const summaries = [];
    for (const target of targets) {
      const pull_number = target.number;
      const files = await github.paginate(github.rest.pulls.listFiles, {...repo, pull_number, per_page: 100});
      if (needsReview(target, files)) {
        const reviews = await github.paginate(github.rest.pulls.listReviews, {...repo, pull_number, per_page: 100});
        const approved = approvals(reviews, target.user.login, sha);
        passed = passed && approved.length > 0;
        summaries.push(`PR #${pull_number}: at least one of ${eligible(target.user.login).join(', ')} must approve commit ${sha}. `
          + (approved.length ? `Approved by: ${approved.join(', ')}.` : 'No qualifying approval.')
          + (files.length !== target.changed_files ? ' Incomplete file list; review required conservatively.' : ''));
        try {
          await notifyReviewers(github, repo, target, reviews);
        } catch (error) {
          core.warning(`PR #${pull_number}: reviewers could not be notified (HTTP ${error.status ?? 'unknown'}): ${error.message}`);
          summaries.push(`PR #${pull_number}: reviewers could not be notified. See the workflow warnings, then rerun the workflow.`);
        }
      } else {
        summaries.push(`PR #${pull_number}: no changes in the monitored API surfaces.`);
      }
      const {data: current} = await github.rest.pulls.get({...repo, pull_number});
      if (current.head.sha !== sha || current.base.sha !== target.base.sha || current.state !== 'open') {
        passed = false;
        summaries.push(`PR #${pull_number} changed during evaluation. Wait for the next event or rerun the approval workflow.`);
      }
    }
    const summary = summaries.join('\n\n') || 'No open pull requests remain on this commit.';
    await github.rest.checks.update({
      ...repo, check_run_id: check.id, status: 'completed', conclusion: passed ? 'success' : 'failure',
      output: {title: CHECK, summary},
    });
    await core.summary.addHeading(CHECK).addRaw(summary).write();
  } catch (error) {
    await github.rest.checks.update({
      ...repo, check_run_id: check.id, status: 'completed', conclusion: 'failure',
      output: {title: CHECK, summary: 'API review could not be verified. Rerun after resolving the workflow error.'},
    });
    throw error;
  }
}

module.exports = {apiPath, approvals, pullNumbers, evaluate};
