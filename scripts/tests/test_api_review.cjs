const {test} = require('node:test');
const assert = require('node:assert/strict');
const {apiPath, approvals, pullNumbers, evaluate} = require('../api_review.cjs');

const sha = 'a'.repeat(40);
function review(login, state, id = 1, commit = sha) {
  return {id, user: {login}, state, commit_id: commit};
}
function fixture(files = [{filename: 'crates/protocols/src/chat.rs'}]) {
  const pr = {number: 1, state: 'open', head: {sha}, base: {sha: 'b'.repeat(40)}, user: {login: 'contributor'},
    changed_files: files.length, labels: [], requested_reviewers: []};
  const state = {pr, files, reviews: [], comments: [], requested: [], checks: [], warnings: [], lookups: 0};
  const github = {rest: {
    pulls: {
      get: async () => ({data: ++state.lookups % 2 === 0 && state.current ? state.current : pr}),
      listFiles: 'files', listReviews: 'reviews', list: 'pulls',
      requestReviewers: async params => { state.requested.push(params.reviewers); },
    },
    issues: {listComments: 'comments', createComment: async params => {
      state.comments.push({user: {login: 'github-actions[bot]', type: 'Bot'}, body: params.body});
    }},
    checks: {create: async params => {state.created = params; return {data: {id: 42}};},
      update: async params => {state.checks.push(params);}},
    repos: {listPullRequestsAssociatedWithCommit: 'associated'},
  }, paginate: async method => state[method] || []};
  const core = {summary: {addHeading() {return this;}, addRaw() {return this;}, async write() {}}, warning(message) {state.warnings.push(message);}, setFailed() {}};
  return {state, github, core, context: {repo: {owner: 'smg-project', repo: 'smg'}}};
}

test('monitors interfaces and policy, without treating test and documentation edits as API changes', () => {
  assert.ok(apiPath('crates/protocols/src/chat.rs'));
  assert.ok(apiPath('crates/grpc_client/proto/tokenspeed_scheduler.proto'));
  assert.ok(apiPath('model_gateway/src/server.rs'));
  assert.ok(apiPath('bindings/python/src/smg/router_args.py'));
  assert.ok(apiPath('clients/python/smg_client/types/chat.py'));
  assert.ok(apiPath('scripts/api_review.cjs'));
  assert.ok(apiPath('crates/grand_central/contracts/smg-policy.wit.in'));
  assert.ok(apiPath('crates/wasm/src/interface/spec.wit'));
  assert.equal(apiPath('model_gateway/src/routers/grpc/common/stages/worker_selection/tests/hints.rs'), false);
  assert.equal(apiPath('model_gateway/tests/api/chat.rs'), false);
  assert.equal(apiPath('bindings/python/README.md'), false);
  assert.equal(apiPath('crates/kv_index/src/lib.rs'), false);
});

test('the Go SDK that release/1.16 and release/1.17 still carry stays an API surface', () => {
  assert.ok(apiPath('bindings/golang/client.go'));
  assert.ok(apiPath('bindings/golang/src/lib.rs'));
  assert.equal(apiPath('bindings/golang/client_test.go'), false);
  assert.equal(apiPath('bindings/golang/README.md'), false);
});

test('only a designated non-author approval on the current head counts; comments are not decisions', () => {
  const reviews = [review('hello-alexmcc', 'APPROVED'), review('outsider', 'APPROVED', 2),
    review('slin1237', 'APPROVED', 3, 'old')];
  assert.deepEqual(approvals(reviews, 'hello-alexmcc', sha), []);
  reviews.push(review('CatherineSue', 'APPROVED', 4), review('CatherineSue', 'COMMENTED', 5));
  assert.deepEqual(approvals(reviews, 'hello-alexmcc', sha), ['CatherineSue']);
  reviews.push(review('CatherineSue', 'CHANGES_REQUESTED', 6));
  assert.deepEqual(approvals(reviews, 'hello-alexmcc', sha), []);
  reviews.push(review('CatherineSue', 'APPROVED', 7), review('CatherineSue', 'DISMISSED', 8));
  assert.deepEqual(approvals(reviews, 'hello-alexmcc', sha), []);
});

test('requests eligible reviewers and posts one notice; approval passes on reevaluation', async () => {
  const f = fixture([{filename: 'moved.rs', previous_filename: 'crates/protocols/src/chat.rs'}]);
  f.state.pr.user.login = 'hello-alexmcc';
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  assert.deepEqual(f.state.requested, [['slin1237', 'CatherineSue']]);
  assert.match(f.state.comments[0].body, /@hello-alexmcc @slin1237 @CatherineSue/);
  f.state.pr.requested_reviewers = [{login: 'slin1237'}];
  f.state.reviews = [review('CatherineSue', 'APPROVED')];
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  assert.equal(f.state.created.head_sha, sha);
  assert.equal(f.state.comments.length, 1);
  assert.equal(f.state.requested.length, 1);
});

test('unrelated work passes; explicit labels and incomplete file lists require approval', async () => {
  const f = fixture([{filename: 'README.md'}]);
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  assert.equal(f.state.comments.length, 0);
  f.state.pr.labels = [{name: 'api-change'}];
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  f.state.pr.labels = [];
  f.state.pr.changed_files = 3001;
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
});

test('moving heads and failed API reads cannot leave a successful check', async () => {
  const f = fixture();
  f.state.reviews = [review('slin1237', 'APPROVED')];
  f.state.current = {...f.state.pr, head: {sha: 'c'.repeat(40)}};
  await evaluate(f, 1);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  f.github.paginate = async () => {throw new Error('unavailable');};
  await assert.rejects(evaluate(f, 1), /unavailable/);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
});

test('fork events resolve through GitHub metadata without reading artifacts or PR code', async () => {
  const f = fixture();
  f.context.eventName = 'workflow_run';
  f.context.payload = {workflow_run: {path: '.github/workflows/api-review-events.yml',
    event: 'pull_request_review', head_sha: sha, pull_requests: [],
    head_branch: 'change', head_repository: {owner: {login: 'contributor'}}}};
  const head = {sha, ref: 'change', repo: {owner: {login: 'contributor'}}};
  f.state.pulls = [{number: 7, state: 'open', head}];
  assert.deepEqual(await pullNumbers(f), [7]);
  f.state.associated = [{number: 3, state: 'closed', head: {...head, sha: 'old'}}];
  f.state.pulls = [{number: 7, state: 'open', head: {...head, sha: 'new'}},
    {number: 8, state: 'open', head: {...head, sha: 'unrelated', ref: 'unrelated'}}];
  assert.deepEqual(await pullNumbers(f), [7]);
  f.context.payload.workflow_run.path = '.github/workflows/untrusted.yml';
  await assert.rejects(pullNumbers(f), /Unexpected/);
});


test('PRs sharing a head cannot overwrite each other with an unrelated passing diff', async () => {
  const f = fixture([{filename: 'README.md'}]);
  const peer = {...f.state.pr, number: 2};
  // A commit on the default branch only associates with its merged introducing PR.
  f.state.associated = [{...peer, number: 3, state: 'closed'}];
  f.state.pulls = [f.state.pr, peer];
  f.github.rest.pulls.get = async params => ({data: params.pull_number === 2 ? peer : f.state.pr});
  f.github.paginate = async (method, params) => {
    if (method === 'files' && params.pull_number === 2) return [{filename: 'crates/protocols/src/chat.rs'}];
    return f.state[method] || [];
  };
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  assert.match(f.state.checks.at(-1).output.summary, /PR #2/);
  f.state.reviews = [review('slin1237', 'APPROVED')];
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  const count = f.state.checks.length;
  await evaluate(f, 1, 'old');
  assert.equal(f.state.checks.length, count);
});

test('closing an unapproved PR without open peers cannot publish success', async () => {
  const f = fixture();
  f.state.pr.state = 'closed';
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  assert.equal(f.state.comments.length, 0);
});

test('a fork close event reevaluates a remaining peer on another branch and owner', async () => {
  const f = fixture();
  const peer = {...f.state.pr, number: 2,
    head: {sha, ref: 'other-branch', repo: {owner: {login: 'other-contributor'}}}};
  f.state.pulls = [f.state.pr, peer];
  f.github.rest.pulls.get = async params => ({data: params.pull_number === 2 ? peer : f.state.pr});
  f.github.paginate = async (method, params) => {
    if (method === 'pulls' && params.head) return [];
    if (method === 'files' && params.pull_number === 2) return [{filename: 'README.md'}];
    return f.state[method] || [];
  };
  await evaluate(f, 2, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  f.state.pr.state = 'closed';
  f.state.pulls = [peer];
  // The merged introducing PR can be the only association for a default-branch SHA.
  f.state.associated = [{...f.state.pr, number: 3}];
  f.context.eventName = 'workflow_run';
  f.context.payload = {workflow_run: {path: '.github/workflows/api-review-events.yml',
    event: 'pull_request', head_sha: sha, pull_requests: [],
    head_branch: 'closed-branch', head_repository: {owner: {login: 'contributor'}}}};
  const numbers = await pullNumbers(f);
  assert.deepEqual(numbers, [2]);
  await evaluate(f, numbers[0], sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');

  // The fork policy dispatches the closed fork's number. Its replacement shares the SHA.
  f.context.eventName = 'workflow_dispatch';
  f.context.payload = {inputs: {pull_request: String(f.state.pr.number)}};
  const [closedFork] = await pullNumbers(f);
  assert.equal(closedFork, f.state.pr.number);
  await evaluate(f, closedFork, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  assert.match(f.state.checks.at(-1).output.summary, /PR #2/);
});


test('notification failures stay visible without overriding the approval verdict', async () => {
  const f = fixture();
  f.github.rest.pulls.requestReviewers = async () => {
    throw Object.assign(new Error('Reviews may only be requested from collaborators'), {status: 422});
  };
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'failure');
  assert.match(f.state.checks.at(-1).output.summary, /reviewers could not be notified/);
  f.state.reviews = [review('slin1237', 'APPROVED')];
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  assert.match(f.state.checks.at(-1).output.summary, /reviewers could not be notified/);
  assert.equal(f.state.warnings.length, 2);
  assert.match(f.state.warnings[0], /HTTP 422.*Reviews may only be requested from collaborators/);
  f.state.comments = [];
  f.github.rest.issues.createComment = async () => {
    throw Object.assign(new Error('Server Error'), {status: 502});
  };
  await evaluate(f, 1, sha);
  assert.equal(f.state.checks.at(-1).conclusion, 'success');
  assert.match(f.state.warnings.at(-1), /HTTP 502.*Server Error/);
  assert.doesNotMatch(f.state.checks.at(-1).output.summary, /Server Error|Check reviewer access/);
});
