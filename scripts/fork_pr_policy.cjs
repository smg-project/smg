const MARKER = '<!-- smg-fork-pr-warning -->';
const GRACE_PERIOD = 7 * 24 * 60 * 60 * 1000;

function openFork(pr) {
  const head = pr.head.repo?.id;
  return pr.state === 'open' && pr.user?.type === 'User' && head && head !== pr.base.repo.id;
}

async function hasWrite(github, repo, username) {
  try {
    const {data} = await github.rest.repos.getCollaboratorPermissionLevel({...repo, username});
    // GitHub maps maintain to write and custom roles to their base permission.
    return ['write', 'admin'].includes(data.permission);
  } catch (error) {
    if (error.status === 404) return false;
    throw error;
  }
}

async function checkPull(github, repo, pr, now) {
  if (!openFork(pr) || !await hasWrite(github, repo, pr.user.login)) return;
  const issue = {...repo, issue_number: pr.number};
  const comments = await github.paginate(github.rest.issues.listComments, {...issue, per_page: 100});
  const warning = comments.find(({user, body}) => user?.login === 'github-actions[bot]' &&
    user.type === 'Bot' && body?.startsWith(MARKER + '\n'));

  if (!warning) {
    await github.rest.issues.createComment({...issue, body: [
      MARKER,
      '> [!WARNING]',
      `> @${pr.user.login}, you have write access to this repository. Please push these commits to a branch in \`${repo.owner}/${repo.repo}\` and open a replacement PR so Claude and Codex can review it.`,
      '>',
      '> This fork PR will close automatically seven days after this warning. You can link the replacement PR here to keep the discussion connected.',
    ].join('\n')});
    return;
  }

  if (Date.parse(warning.created_at) <= now - GRACE_PERIOD) {
    // A scheduled run may have listed this PR before it was closed or access changed.
    const pull = {...repo, pull_number: pr.number};
    const {data: current} = await github.rest.pulls.get(pull);
    if (openFork(current) && await hasWrite(github, repo, current.user.login)) {
      await github.rest.pulls.update({...pull, state: 'closed'});
      return warning;
    }
  }
}

module.exports = async function enforce({github, context, core}, now = Date.now()) {
  const repo = context.repo;
  const pulls = context.eventName === 'pull_request_target'
    ? [(await github.rest.pulls.get({...repo, pull_number: context.payload.number})).data]
    : await github.paginate(github.rest.pulls.list, {...repo, state: 'open', per_page: 100});

  const closed = [];
  for (const pr of pulls) {
    try {
      const warning = await checkPull(github, repo, pr, now);
      if (warning) {
        closed.push(pr.number);
        await github.rest.issues.createComment({...repo, issue_number: pr.number,
          body: `Closed after the seven-day [warning](${warning.html_url}) because the author still has write access. Please continue in a PR from a branch in \`${repo.owner}/${repo.repo}\`.`});
      }
    } catch (error) {
      core.setFailed(`Fork policy for PR #${pr.number}: ${error.message}`);
    }
  }
  return closed;
};
