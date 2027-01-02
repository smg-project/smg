const test = require('node:test');
const assert = require('node:assert/strict');
const cancelPrWorkflows = require('../cancel_pr_workflows.cjs');

const headSha = 'a'.repeat(40), olderSha = 'b'.repeat(40), closedAt = '2027-01-02T07:00:00Z';

function makeRun(id, overrides = {}) {
  return {id, name: `Workflow ${id}`, path: '.github/workflows/pr-test-rust.yml', event: 'pull_request',
    status: 'in_progress', head_branch: 'feat/example', head_sha: headSha,
    head_repository: {full_name: 'smg-project/smg'}, created_at: '2027-01-02T06:55:00Z',
    pull_requests: [], ...overrides};
}

function fixture(runsByStatus = {}, openPulls = []) {
  const cancelledIds = [], failures = [], outputs = {};
  const state = {current: {number: 42, state: 'closed', closed_at: closedAt}, runStatus: {}};
  const context = {eventName: 'pull_request', runId: 900, repo: {owner: 'smg-project', repo: 'smg'},
    payload: {action: 'closed', pull_request: {number: 42, closed_at: closedAt,
      head: {ref: 'feat/example', sha: headSha, repo: {full_name: 'smg-project/smg'}}}}};
  const github = {rest: {
    pulls: {list: 'pulls', get: async ({owner, repo, pull_number}) => {
      assert.deepEqual([owner, repo, pull_number], ['smg-project', 'smg', 42]);
      return {data: state.current};
    }},
    actions: {
      listWorkflowRunsForRepo: async ({branch, status, per_page, page}) => {
        assert.deepEqual([branch, per_page], [context.payload.pull_request.head.ref, 100]);
        const pages = runsByStatus[status] || [];
        return {data: {total_count: pages.reduce((n, p) => n + p.length, 0), workflow_runs: pages[page - 1] || []}};
      },
      getWorkflowRun: async ({run_id}) => ({data: {id: run_id, status: state.runStatus[run_id] || 'in_progress'}}),
      cancelWorkflowRun: async ({run_id}) => { cancelledIds.push(run_id); },
    }},
    paginate: async (endpoint, params) => {
      assert.deepEqual([endpoint, params.state, params.per_page], ['pulls', 'open', 100]);
      assert.equal(params.head, `smg-project:${context.payload.pull_request.head.ref}`);
      return openPulls;
    }};
  const core = {info() {}, setOutput: (k, v) => { outputs[k] = v; }, setFailed: m => failures.push(m)};
  return {context, github, state, cancelledIds, failures, outputs,
    run: () => cancelPrWorkflows({github, context, core})};
}

test('cancels active PR and review runs in lifecycle order while sparing own run, relays, pushes, and forks', async () => {
  const f = fixture({
    requested: [[makeRun(104, {status: 'requested', pull_requests: [{number: 42}]})]],
    pending: [[makeRun(105, {status: 'pending'})]],
    waiting: [[makeRun(103, {status: 'waiting', event: 'pull_request_review', path: '.github/workflows/codex-code-review.yml'})]],
    queued: [[makeRun(102, {status: 'queued', head_sha: olderSha}),
      makeRun(202, {status: 'queued', path: '.github/workflows/api-review-events.yml'})]],
    in_progress: [[makeRun(101), makeRun(900), makeRun(201, {path: '.github/workflows/cancel-pr-workflows.yml'}),
      makeRun(204, {event: 'push'}), makeRun(205, {head_repository: {full_name: 'fork-owner/smg'}}),
      makeRun(206, {pull_requests: [{number: 99}]}), makeRun(207, {created_at: '2027-01-02T07:00:05Z'})]],
  });
  assert.deepEqual(await f.run(), [104, 105, 103, 102, 101]);
  assert.equal(f.outputs.closed, 'true');
  assert.deepEqual(f.failures, []);
});

test('handles pre-scan, mid-scan, and error-path closed state and protects open peers on the branch', async () => {
  const reopened = fixture({queued: [[makeRun(11, {status: 'queued'})]]});
  reopened.state.current = {number: 42, state: 'open', closed_at: null};
  reopened.github.rest.actions.listWorkflowRunsForRepo = async () => assert.fail('must not list runs');
  assert.deepEqual(await reopened.run(), []);
  assert.equal(reopened.outputs.closed, undefined);
  const rechecked = fixture({}, [{number: 42, head: {sha: headSha}}]);
  let gets = 0;
  rechecked.github.rest.pulls.get = async () => ({data: {number: 42, state: ++gets === 1 ? 'closed' : 'open'}});
  rechecked.github.rest.actions.listWorkflowRunsForRepo = async () => assert.fail('must not list runs');
  assert.deepEqual(await rechecked.run(), []);
  assert.equal(rechecked.outputs.closed, undefined);
  assert.deepEqual([gets, rechecked.failures], [2, []]);
  const midScan = fixture({in_progress: [[makeRun(88)]]});
  midScan.github.rest.actions.cancelWorkflowRun = async ({run_id}) => {
    midScan.cancelledIds.push(run_id);
    midScan.state.current = {number: 42, state: 'open', closed_at: null};
  };
  assert.deepEqual(await midScan.run(), [88]);
  assert.equal(midScan.outputs.closed, undefined);
  assert.deepEqual(midScan.failures, []);
  const failedRecheck = fixture({in_progress: [[makeRun(89)]]});
  let finalGets = 0;
  failedRecheck.github.rest.pulls.get = async ({owner, repo, pull_number}) => {
    assert.deepEqual([owner, repo, pull_number], ['smg-project', 'smg', 42]);
    if (++finalGets === 1) return {data: failedRecheck.state.current};
    throw Object.assign(new Error('Bad Gateway'), {status: 502});
  };
  assert.deepEqual(await failedRecheck.run(), [89]);
  assert.equal(failedRecheck.outputs.closed, undefined);
  assert.deepEqual(failedRecheck.failures, ['Failed to recheck PR #42: Bad Gateway']);
  const peerFail = fixture(), failing = fixture(), recheckFail = fixture({}, [{number: 42, head: {sha: headSha}}]);
  peerFail.github.paginate = async () => { throw new Error('502'); };
  failing.github.rest.actions.listWorkflowRunsForRepo = async () => { throw new Error('502'); };
  let rg = 0;
  recheckFail.github.rest.pulls.get = async () => { if (++rg === 2) throw new Error('502'); return {data: recheckFail.state.current}; };
  for (const c of [peerFail, failing, recheckFail]) { await assert.rejects(c.run(), /502/); assert.equal(c.outputs.closed, 'true'); }
  const sameSha = fixture({in_progress: [[makeRun(300)]]}, [{number: 43, head: {sha: headSha}}]);
  assert.deepEqual(await sameSha.run(), []);
  const peerSha = 'c'.repeat(40);
  const f = fixture({in_progress: [[makeRun(301, {head_sha: peerSha}),
    makeRun(302, {head_sha: olderSha, pull_requests: [{number: 43}]}),
    makeRun(303, {head_sha: olderSha, pull_requests: [{number: 42}, {number: 43}]}),
    makeRun(304, {head_sha: 'd'.repeat(40)}), makeRun(305, {head_sha: olderSha, pull_requests: [{number: 42}]}),
    makeRun(306, {head_sha: olderSha})]]}, [{number: 42, head: {sha: olderSha}}, {number: 43, head: {sha: peerSha}}]);
  f.context.payload.pull_request.head.sha = olderSha;
  assert.deepEqual(await f.run(), [305, 306]);
  assert.equal(f.outputs.closed, 'true');
});

test('catches status transitions, restarts shifted scans, passes at 500 runs, and fails at 501', async () => {
  const full = start => Array.from({length: 100}, (_, i) => makeRun(start + i, {status: 'queued'}));
  const moving = fixture();
  let phase = 0, shiftCalls = 0;
  moving.github.rest.actions.listWorkflowRunsForRepo = async ({status, page}) => {
    if (status === 'in_progress' && ++phase >= 2 && page === 1) {
      return {data: {total_count: 1, workflow_runs: [makeRun(77)]}};
    }
    if (status === 'queued') {
      if (++shiftCalls === 1) return {data: {total_count: 101, workflow_runs: full(1000)}};
      if (shiftCalls === 2) return {data: {total_count: 100, workflow_runs: []}};
      return {data: {total_count: 100, workflow_runs: page === 1 ? [...full(1000).slice(1), makeRun(101, {status: 'queued'})] : []}};
    }
    return {data: {total_count: 0, workflow_runs: []}};
  };
  const ids = await moving.run();
  assert.ok(ids.includes(77) && ids.includes(101) && moving.failures.length === 0);
  const five = [full(1000), full(2000), full(3000), full(4000), full(5000)];
  const exact500 = fixture({queued: five});
  assert.equal((await exact500.run()).length, 500);
  assert.deepEqual(exact500.failures, []);
  const over500 = fixture({queued: [...five, [makeRun(6000, {status: 'queued'})]]});
  await over500.run();
  assert.ok(over500.failures.some(m => /truncated at 500 runs/.test(m)));
  const unstable = fixture();
  let tick = 200;
  unstable.github.rest.actions.listWorkflowRunsForRepo = async ({status, page}) =>
    ({data: status === 'queued' ? {total_count: --tick, workflow_runs: page === 1 ? full(1000) : []} : {total_count: 0, workflow_runs: []}});
  await unstable.run();
  assert.ok(unstable.failures.some(m => /kept changing/.test(m)));
});

test('ignores completed 409/422 races, fails on active 409/422 or 5xx, and rejects non-internal events', async () => {
  const f = fixture({in_progress: [[makeRun(1), makeRun(2), makeRun(3), makeRun(4), makeRun(5), makeRun(6)]]});
  f.state.runStatus = {1: 'completed', 2: 'completed'};
  f.github.rest.actions.cancelWorkflowRun = async ({run_id}) => {
    if (run_id === 1 || run_id === 6) throw Object.assign(new Error('Conflict'), {status: 409});
    if (run_id === 2 || run_id === 3) throw Object.assign(new Error('Unprocessable'), {status: 422});
    if (run_id === 4) throw Object.assign(new Error('Bad Gateway'), {status: 502});
    f.cancelledIds.push(run_id);
  };
  assert.deepEqual(await f.run(), [5]);
  assert.deepEqual(f.failures, ['Failed to cancel run 3: Unprocessable',
    'Failed to cancel run 4: Bad Gateway', 'Failed to cancel run 6: Conflict']);
  for (const mutate of [c => { c.eventName = 'push'; }, c => { c.payload.action = 'opened'; },
    c => { c.payload.pull_request.head.repo.full_name = 'fork-owner/smg'; },
    c => { c.payload.pull_request.head.repo = null; }, c => { c.payload.pull_request.head.ref = ''; }]) {
    const g = fixture();
    mutate(g.context);
    g.github.rest.pulls.get = async () => assert.fail('must not query pull request');
    assert.deepEqual(await g.run(), []);
  }
});
