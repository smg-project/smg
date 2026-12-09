const test = require('node:test');
const assert = require('node:assert/strict');
const enforce = require('../fork_pr_policy.cjs');

const start = Date.parse('2026-01-01T09:30:00Z');
const week = 7 * 24 * 60 * 60 * 1000;

function fixture() {
  const pr = {number: 42, state: 'open', draft: true, head: {repo: {id: 2}, ref: 'feature'}, base: {repo: {id: 1}},
    user: {login: 'author', type: 'User'}, created_at: '2020-01-01T00:00:00Z'};
  const comments = [], failures = [];
  const context = {eventName: 'workflow_run', repo: {owner: 'smg-project', repo: 'smg'},
    payload: {repository: {id: 1}, workflow_run: {path: '.github/workflows/api-review-events.yml',
      event: 'pull_request', conclusion: 'success', pull_requests: [],
      head_repository: {id: 2, owner: {login: 'fork-owner'}}, head_branch: 'feature'}}};
  const github = {rest: {
    repos: {getCollaboratorPermissionLevel: async ({username}) => {
      assert.equal(username, pr.user.login);
      return {data: {permission: 'write'}};
    }},
    issues: {listComments: 'comments', createComment: async ({body, issue_number}) => {
      assert.equal(issue_number, pr.number);
      comments.push({body, html_url: `https://github.com/smg-project/smg/pull/42#issuecomment-${comments.length + 1}`,
        user: {login: 'github-actions[bot]', type: 'Bot'},
        created_at: new Date(start).toISOString()});
    }},
    pulls: {list: 'pulls', get: async () => ({data: pr}), update: async ({pull_number, state}) => {
      assert.equal(pull_number, pr.number);
      pr.state = state;
    }},
  }, paginate: async (endpoint, params) => {
    assert.equal(params.per_page, 100);
    if (endpoint === 'pulls') {
      assert.equal(params.head, context.eventName === 'schedule' ? undefined : 'fork-owner:feature');
    }
    return endpoint === 'comments' ? comments : [pr];
  }};
  return {pr, comments, failures, github, context, run: now => enforce(
    {github, context, core: {setFailed: message => failures.push(message)}}, now)};
}

test('existing and new fork PRs get one full week from the bot warning, including drafts', async () => {
  for (const event of ['schedule', 'workflow_run']) {
    const f = fixture();
    f.context.eventName = event;
    assert.deepEqual(await f.run(start), []);
    assert.equal(f.pr.state, 'open');
    assert.match(f.comments[0].body, /@author.*replacement PR/s);
    assert.match(f.comments[0].body, /seven days/);
    f.pr.updated_at = new Date(start + week - 1).toISOString();
    assert.deepEqual(await f.run(start + week - 1), []);
    assert.equal(f.pr.state, 'open');
    assert.deepEqual(await f.run(start + week), [f.pr.number]);
    assert.equal(f.pr.state, 'closed');
    assert.equal(f.comments.length, 2);
    assert.ok(f.comments[1].body.includes(f.comments[0].html_url));
    assert.deepEqual(await f.run(start + week), []);
    assert.equal(f.comments.length, 2);
    assert.deepEqual(f.failures, []);
  }
});

test('unrelated relays and similarly named branches cannot trigger a warning', async () => {
  for (const change of [{path: '.github/workflows/other.yml'}, {event: 'push'}, {conclusion: 'failure'},
    {head_repository: {id: 1, owner: {login: 'smg-project'}}}, {head_repository: null}, {head_branch: ''}]) {
    const f = fixture();
    Object.assign(f.context.payload.workflow_run, change);
    f.github.paginate = async () => assert.fail('An unrelated relay must not query PRs');
    assert.deepEqual(await f.run(start), []);
  }
  for (const head of [{repo: {id: 3}, ref: 'feature'}, {repo: {id: 2}, ref: 'another-branch'}]) {
    const f = fixture();
    f.pr.head = head;
    assert.deepEqual(await f.run(start), []);
    assert.deepEqual(f.comments, []);
  }
});

test('only an open fork by a human with effective write or admin access is warned', async () => {
  for (const [permission, expected] of [['admin', 1], ['write', 1], ['read', 0], ['none', 0]]) {
    const f = fixture();
    f.github.rest.repos.getCollaboratorPermissionLevel = async () => ({data: {permission}});
    await f.run(start);
    assert.equal(f.comments.length, expected);
  }
  for (const change of [{head: {repo: {id: 1}}}, {head: {repo: null}}, {state: 'closed'},
    {user: {login: 'service[bot]', type: 'Bot'}}]) {
    const f = fixture();
    Object.assign(f.pr, change);
    await f.run(start);
    assert.equal(f.comments.length, 0);
  }
});

test('a copied warning cannot shorten the grace period', async () => {
  const f = fixture();
  await f.run(start);
  f.comments[0].user = f.pr.user;
  await f.run(start + week);
  assert.equal(f.pr.state, 'open');
  assert.equal(f.comments.length, 2);
});

test('closure requires a fresh open fork and a successful permission check', async () => {
  for (const reason of ['closed', 'revoked', 'unavailable', 'missing']) {
    const f = fixture();
    await f.run(start);
    f.context.eventName = 'schedule';
    const {repos, pulls} = f.github.rest;
    let lookups = 0;
    if (reason === 'closed') pulls.get = async () => ({data: {...f.pr, state: 'closed'}});
    repos.getCollaboratorPermissionLevel = async () => {
      if (++lookups === 1) return {data: {permission: 'write'}};
      if (reason === 'missing' || reason === 'unavailable') {
        throw Object.assign(new Error(reason), {status: reason === 'missing' ? 404 : 503});
      }
      return {data: {permission: 'read'}};
    };
    await f.run(start + week);
    assert.equal(f.pr.state, 'open');
    assert.equal(f.failures.length, reason === 'unavailable' ? 1 : 0);
  }
});
