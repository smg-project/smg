"""The digest derives its lists and links from GitHub, even when ranking fails."""

import json
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
import yaml

from scripts import pr_digest as digest

DATA = json.loads((Path(__file__).parent / "fixtures/pr_digest.json").read_text())
NOW = datetime.fromisoformat(DATA["now"])
OWNER, BOT = DATA["review"], DATA["bot"]
CODEOWNERS = {oid: "\n".join(lines) for oid, lines in DATA["codeowners"].items()}
OUTSIDE, READY, WAITING, STALE = (
    "From outside contributors",
    "Ready for a maintainer",
    "Waiting on the author",
    "Stale",
)


def entry(**changes):
    pull = DATA["pull"] | changes
    return digest.entry(pull, digest.codeowners(CODEOWNERS[pull["baseRefOid"]]), NOW)


def test_each_pull_has_only_the_first_applicable_group():
    old = {"updatedAt": "2026-12-06T16:00:00Z"}
    assert entry(**old, authorAssociation="NONE", reviews=[BOT])["group"] == OUTSIDE
    assert entry(**old, authorAssociation="CONTRIBUTOR")["group"] == OUTSIDE
    assert entry(**old, reviews=[OWNER | {"state": "CHANGES_REQUESTED"}])["group"] == WAITING
    assert entry(**old, reviews=[BOT])["group"] == WAITING
    assert entry(**old, reviews=[OWNER])["group"] == STALE
    assert entry(updatedAt="2026-12-06T16:00:01Z", reviews=[OWNER])["group"] is None
    for association in ("MEMBER", "OWNER", "COLLABORATOR"):
        assert entry(authorAssociation=association)["group"] == READY
    assert entry(authorAssociation="NONE", author=BOT["author"])["group"] == READY


@pytest.mark.parametrize(
    ("created", "days"),
    [
        ("2026-12-12T16:00:00Z", 1),
        ("2026-12-13T16:00:00Z", 0),
        ("2026-12-13T16:00:01Z", 0),
    ],
)
def test_age_in_whole_days_includes_pulls_opened_during_collection(created, days):
    assert entry(createdAt=created)["age"] == days


def test_only_current_decisive_reviews_count_and_bots_cannot_approve_for_owners():
    approved = BOT | {"state": "APPROVED", "submittedAt": "2026-12-13T14:00:00Z"}
    claude = BOT | {"author": {"__typename": "Bot", "login": "claude[bot]"}}
    assert entry(reviews=[approved, BOT])["group"] == READY
    assert entry(reviews=[BOT, approved, claude])["group"] == WAITING
    assert entry(reviews=[BOT | {"commit": {"oid": "old"}}])["group"] == READY
    assert entry(reviews=[BOT, approved | {"state": "COMMENTED"}])["group"] == WAITING
    assert entry(reviews=[OWNER | {"state": "DISMISSED"}])["group"] == READY
    assert entry(reviews=[OWNER | {"commit": {"oid": "old"}}])["group"] == READY
    assert entry(reviews=[OWNER], author=OWNER["author"])["group"] == READY
    machine = OWNER | {"author": {"__typename": "User", "login": "smg-project-bot"}}
    assert entry(reviews=[machine])["group"] == READY
    human = OWNER | {"state": "CHANGES_REQUESTED"}
    assert entry(reviews=[human], contexts=[])["group"] == WAITING
    assert entry(reviews=[human | {"commit": {"oid": "old"}}], contexts=[])["group"] is None


def test_required_checks_include_status_contexts_and_ignore_optional_failures():
    run, status, optional = DATA["pull"]["contexts"]
    assert entry()["group"] == READY
    for result in ("NEUTRAL", "SKIPPED"):
        assert entry(contexts=[run | {"conclusion": result}, optional])["group"] == READY
    for checks in ([], [run, status | {"state": "FAILURE"}], [run | {"conclusion": None}]):
        assert entry(contexts=checks)["group"] is None


def test_a_required_job_that_has_not_reported_yet_is_not_a_pass():
    def rule(name):
        return {"parameters": {"requiredStatusChecks": [{"context": name}]}}

    assert entry(rules=[rule("finish")])["group"] == READY
    assert entry(rules=[rule("build")])["group"] is None
    assert entry(refUpdateRule={"requiredStatusCheckContexts": ["build"]})["group"] is None
    assert (
        entry(contexts=[DATA["pull"]["contexts"][0] | {"status": "IN_PROGRESS"}])["group"] is None
    )


def test_last_matching_owner_rule_wins_and_every_area_needs_approval():
    specific = {"path": "crates/grpc_client/proto/vllm_engine.proto"}
    owner = OWNER | {"author": {"__typename": "User", "login": "njhill"}}
    assert entry(files=[specific], reviews=[owner])["group"] is None
    assert (
        entry(files=[specific, {"path": "crates/auth/lib.rs"}], reviews=[owner])["group"] == READY
    )
    assert entry(files=[{"path": "crates/authentic/lib.rs"}])["area"] == "general"
    assert entry(files=[{"path": "crates/auth/lib.rs"}])["area"] == "crates/auth"
    paths = [{"path": "README.md"}, {"path": "crates/protocols/src/lib.rs"}]
    assert entry(files=paths)["area"] == "crates/protocols +1"
    assert entry(files=paths, reviews=[OWNER])["area"] == "crates/protocols +1"


@pytest.mark.parametrize(
    "path",
    [
        "crates/protocols/src/lib.rs",
        "x.proto",
        ".github/workflows/a",
        "deploy/helm/b",
        "crates/auth/c",
    ],
)
def test_critical_paths(path):
    assert entry(files=[{"path": path}])["critical"]


@pytest.mark.parametrize(
    ("title", "critical"),
    [
        ("fix!: drop old encoding", True),
        ("feat(api)!: remove a field", True),
        ("docs: say hello!", False),
        ("fix(parser): handle the != operator", False),
        ("docs: explain feat!: in the guide", False),
    ],
)
def test_only_a_breaking_marker_makes_a_title_critical(title, critical):
    assert entry(title=title)["critical"] is critical


def test_critical_release_base_and_path_boundaries():
    assert entry(baseRefName="release/1.2")["critical"]
    assert not entry(files=[{"path": "crates/authz/a.proto.bak"}])["critical"]


def test_schema_requires_a_complete_permutation_of_the_input_numbers():
    model = DATA["model"]
    a, b = model["items"]
    paths = {41: [], 42: []}
    assert list(digest.validate(json.dumps(model), paths)) == [42, 41]
    for reply in ([], model | {"extra": 0}, {"items": [a]}, {"items": [a, a]}):
        with pytest.raises(ValueError):
            digest.validate(json.dumps(reply), paths)
    for invalid in (
        {"number": 43},
        {"number": True},
        {"number": "42"},
        {"extra": 3},
        {"clause": 0},
        {"clause": "x" * 121},
        {"clause": "<@> https://bad.test"},
    ):
        with pytest.raises(ValueError):
            digest.validate(json.dumps({"items": [a | invalid, b]}), paths)
    with pytest.raises(ValueError):
        digest.validate('{"items":[{"number":99,"number":41,"clause":"duplicate"}]}', {41: []})
    with pytest.raises(ValueError):
        digest.validate('{"items":[{"number":true,"clause":"invalid"}]}', {1: []})


def test_only_script_links_survive_in_both_formats():
    ranking = digest.validate(json.dumps(DATA["model"]), {41: [], 42: []})
    slack, markdown = digest.render([entry(), entry(number=42)], ranking)
    assert slack.index("|#42>") < slack.index("|#41>")
    assert "[#42](https://github.com/smg-project/smg/pull/42)" in markdown
    for text in (slack, markdown):
        assert "10d" in text and "general" in text and "&amp; links" in text
        assert text.count("https://") == 2
        assert not any(x in text for x in ("@", "`", "www.", "foo.net", "<@"))
    assert "|" not in ranking[42] and "<" not in ranking[42] and ">" not in ranking[42]
    hostile = entry(title="A & B < C > D\n<@U123> @channel [click](https://bad.test) `a` |")
    for text in digest.render([hostile], {}):
        assert "A &amp; B &lt; C &gt; D" in text
        assert "@" not in text and "bad.test" not in text
        assert len(text.splitlines()) == 3
    assert digest.plain("Update metadata: x & y") == "Update metadata: x & y"
    assert digest.plain("Reject HTTP:/example localhost:9000 https://x 测试.中国") == "Reject"
    assert digest.plain("Release v1.2.3 at 192.0.2.1") == "Release v1.2.3 at"


def render_text(row, ranked):
    ranking = {}
    if ranked:
        raw = json.dumps({"items": [{"number": 41, "clause": row["title"]}]})
        ranking = digest.validate(raw, {41: row["paths"]})
        row = row | {"title": "Unused fallback"}
    return digest.render([row], ranking)


@pytest.mark.parametrize("suffix", ["1", "_x"])
def test_title_limit_cannot_create_a_link(suffix):
    prefix = "x" * 111
    row = entry(title=f"{prefix} evil.com{suffix}")
    for text in digest.render([row], {}):
        assert f"{prefix} · 10d" in text


@pytest.mark.parametrize("ranked", [False, True], ids=["title", "clause"])
def test_changed_filenames_keep_their_stems_without_allowing_links(ranked):
    row = entry(**DATA["filenames"])
    row["title"] += " https://bad.test/turn.rs unrelated.rs"
    for text in render_text(row, ranked):
        assert "state four rules of turn and membership as assertions" in text
        assert not any(
            word in text for word in ("bad.test", "unrelated", "turn.rs", "membership.rs")
        )


@pytest.mark.parametrize("ranked", [False, True], ids=["title", "clause"])
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("single.rs", "Edit single"),
        ("place/single.rs", "Edit place/single"),
        ("src/place/single.rs", "Edit src/place/single"),
        ("lace/single.rs", "Edit"),
        ("evil.com/y.rs", "Edit evil-com/y"),
    ],
)
def test_filename_matches_start_at_path_boundaries(name, expected, ranked):
    files = [{"path": "src/place/single.rs"}, {"path": "x/evil.com/y.rs"}]
    for text in render_text(entry(title=f"Edit {name}", files=files), ranked):
        assert f"{expected} · 10d" in text


@pytest.mark.parametrize("ranked", [False, True], ids=["title", "clause"])
def test_only_the_digest_can_format_a_critical_badge(ranked):
    row = entry(title=DATA["markup"])
    slack, markdown = render_text(row, ranked)
    assert not row["critical"]
    assert "critical" in slack and "urgent" in slack
    assert not any(mark in slack.splitlines()[1] for mark in "*_~@`")
    assert "**critical**" not in markdown


@pytest.mark.parametrize("ranked", [False, True])
def test_the_line_limit_counts_headers_and_footer_and_keeps_critical_rows_first(ranked):
    rows = [entry(number=n) for n in range(1, 61)]
    rows += [entry(number=61, reviews=[OWNER]), entry(number=62, reviews=[BOT])]
    rows += [entry(number=63, title="fix!: critical"), entry(number=64, authorAssociation="NONE")]
    ranking = {pr["number"]: "change" for pr in rows if pr["group"]} if ranked else {}
    slack, markdown = digest.render(rows, ranking)
    assert len(slack.splitlines()) == len(markdown.splitlines()) == 40
    assert slack.index(OUTSIDE) < slack.index(READY) < slack.index("|#63>") < slack.index("|#1>")
    assert WAITING in slack and "|#61>" not in slack
    assert "1 other" in slack.splitlines()[-1] and "27 more" in slack.splitlines()[-1]


@pytest.mark.parametrize(
    ("outside", "ready", "shown"),
    [(36, 6, (31, 6)), (36, 36, (19, 18)), (6, 36, (6, 31))],
)
def test_unranked_lists_take_turns_until_the_line_limit(outside, ready, shown):
    rows = [entry(number=n, authorAssociation="NONE") for n in range(1, outside + 1)]
    rows += [entry(number=100 + n, createdAt=DATA["now"]) for n in range(ready)]
    for text in digest.render(rows, {}):
        assert len(text.splitlines()) == 40
        assert tuple(section.count("/pull/") for section in text.split(READY)) == shown
        assert f"{outside + ready - sum(shown)} more omitted" in text


def page(nodes, cursor=None):
    return {"nodes": nodes, "pageInfo": {"hasNextPage": bool(cursor), "endCursor": cursor}}


def test_collection_pages_open_pulls_and_each_nested_connection(monkeypatch):
    calls = []

    def github(query, **variables):
        calls.append(variables)
        assert "body" not in query and "comments" not in query
        if "number" not in variables:
            if variables.get("cursor"):
                return {"pullRequests": page([{"number": 41, "isDraft": False}])}
            return {"pullRequests": page([{"number": 40, "isDraft": True}], "next")}
        assert variables["number"] == 41
        for name in ("labels", "reviewRequests"):
            assert name not in query and name not in variables
        assert "baseRefOid" in query and "changeType" in query and "changedFiles" in query
        pr = DATA["pull"].copy()
        for name in ("files", "reviews", "contexts", "rules"):
            nodes = pr[name] if name != "reviews" else [BOT]
            if variables.get(name) != name:
                pr[name] = page([], name)
            else:
                pr[name] = page(nodes)
        pr["statusCheckRollup"] = {"contexts": pr.pop("contexts")}
        pr["baseRef"] = {"rules": pr.pop("rules"), "refUpdateRule": pr.pop("refUpdateRule")}
        return {"pullRequest": pr}

    monkeypatch.setattr(digest, "graphql", github)
    assert list(digest.collect()) == [DATA["pull"] | {"reviews": [BOT]}]
    assert len(calls) == 4


def details(path, cursor=None, *, change_type="MODIFIED", **changes):
    pr = DATA["pull"] | changes
    pr["files"] = page([{"path": path, "changeType": change_type}], cursor)
    pr["reviews"] = page(pr["reviews"])
    pr["statusCheckRollup"] = {"contexts": page(pr.pop("contexts"))}
    pr["baseRef"] = {"rules": page(pr.pop("rules")), "refUpdateRule": pr.pop("refUpdateRule")}
    return {"pullRequest": pr}


@pytest.mark.parametrize(
    ("latest", "group"),
    [
        ({"reviews": [BOT]}, WAITING),
        ({"reviews": [OWNER | {"state": "CHANGES_REQUESTED"}]}, WAITING),
        ({"reviews": [OWNER]}, None),
        ({"contexts": []}, None),
        ({"rules": [{"parameters": {"requiredStatusChecks": [{"context": "build"}]}}]}, None),
    ],
)
def test_same_head_uses_the_latest_reviews_checks_and_rules(monkeypatch, latest, group):
    first = details("a", "next", changedFiles=2)
    last = details("b", changedFiles=2, **latest)
    api = Mock(side_effect=[first, last])
    monkeypatch.setattr(digest, "graphql", api)
    row = entry(**digest.pull_details(41))
    assert row["group"] == group
    assert row["paths"] == ["a", "b"]


def test_paged_reviews_keep_their_prefix_when_the_final_check_passes(monkeypatch):
    run, status, optional = DATA["pull"]["contexts"]
    first, middle = details("a"), details("a")
    first["pullRequest"]["reviews"] = page([OWNER], "reviews")
    first["pullRequest"]["statusCheckRollup"]["contexts"] = page([run], "second")
    middle["pullRequest"]["statusCheckRollup"]["contexts"] = page([optional], "third")
    required = {"requiredStatusCheckContexts": ["finish", "DCO"]}
    last = details("a", reviews=[BOT], contexts=[status], refUpdateRule=required)
    api = Mock(side_effect=[first, middle, last])
    monkeypatch.setattr(digest, "graphql", api)
    pr = digest.pull_details(41)
    assert pr["reviews"] == [OWNER, BOT]
    assert pr["contexts"] == [run, optional, status]
    assert api.call_args.kwargs["reviews"] == "reviews"
    assert digest.checks_pass(pr) and entry(**pr)["group"] == WAITING


@pytest.mark.parametrize(
    "last_page",
    [None, page([]), page([{"path": "README.md", "changeType": "MODIFIED"}]), page([], "next")],
    ids=["null", "short", "duplicate", "stuck-cursor"],
)
def test_incomplete_file_pages_retry_before_classifying(monkeypatch, last_page):
    first = details("README.md", "next", changedFiles=2, reviews=[OWNER])
    last = details("README.md", changedFiles=2, reviews=[OWNER])
    last["pullRequest"]["files"] = last_page
    retry = details("README.md", changedFiles=2, reviews=[OWNER])
    retry["pullRequest"]["files"]["nodes"].append(
        {"path": "crates/protocols/lib.rs", "changeType": "MODIFIED"}
    )
    api = Mock(side_effect=[first, last, retry])
    monkeypatch.setattr(digest, "graphql", api)
    row = entry(**digest.pull_details(41))
    assert row["paths"] == ["README.md", "crates/protocols/lib.rs"]
    assert row["critical"] and row["group"] == READY
    assert api.call_args.kwargs.get("files") is None


def test_persistently_short_file_listing_reports_the_pull(monkeypatch):
    api = Mock(side_effect=[details("a", changedFiles=2) for _ in range(2)])
    monkeypatch.setattr(digest, "graphql", api)
    with pytest.raises(RuntimeError, match=r"Incomplete files.*#41"):
        digest.pull_details(41)


@pytest.mark.parametrize(
    "revision", [{"headRefOid": "new"}, {"baseRefName": "release/1.16"}, {"baseRefOid": "new"}]
)
def test_a_push_or_retarget_restarts_files_and_required_checks(monkeypatch, revision):
    checks = [{"parameters": {"requiredStatusChecks": [{"context": "release"}]}}]
    api = Mock(
        side_effect=[
            {"pullRequests": page([{"number": 41, "isDraft": False}])},
            details("old.proto", "next"),
            details("second", rules=checks, **revision),
            details("first", rules=checks, **revision),
        ]
    )
    monkeypatch.setattr(digest, "graphql", api)
    (pr,) = digest.collect()
    assert [f["path"] for f in pr["files"]] == ["first"]
    assert not digest.checks_pass(pr)
    assert api.call_args.kwargs.get("files") is None


def test_rename_checks_both_owners_and_both_paths_for_critical_changes(monkeypatch):
    rename = DATA["rename"]
    api = Mock(return_value=details(rename["filename"], change_type="RENAMED", reviews=[OWNER]))
    monkeypatch.setattr(digest, "graphql", api)
    rest = Mock(return_value=json.dumps([rename["filename"], rename["previous_filename"]]).encode())
    monkeypatch.setattr(digest.subprocess, "check_output", rest)
    row = entry(**digest.pull_details(41))
    assert row["critical"] and row["group"] == READY
    assert set(row["paths"]) == set(rename.values())
    assert row["area"] == "crates/protocols +1"
    (args,) = rest.call_args.args
    assert "repos/smg-project/smg/pulls/41/files?per_page=100" in args
    assert "--paginate" in args and "previous_filename" in args[args.index("--jq") + 1]


def test_retarget_during_rename_lookup_discards_the_old_paths(monkeypatch):
    api = Mock(
        side_effect=[
            details("moved.rs", change_type="RENAMED"),
            details("new.rs", baseRefOid="release123"),
            details("new.rs", baseRefOid="release123"),
        ]
    )
    monkeypatch.setattr(digest, "graphql", api)
    monkeypatch.setattr(
        digest.subprocess, "check_output", Mock(return_value=b'["moved.rs","x.proto"]')
    )
    row = entry(**digest.pull_details(41))
    assert row["paths"] == ["new.rs"] and not row["critical"]


def test_one_tool_free_request_gets_only_listed_facts(monkeypatch):
    calls = []
    monkeypatch.setenv("AI_KEY_PROXY", "http://127.0.0.1:8787")
    monkeypatch.setenv("OPENAI_PLACEHOLDER_KEY", "placeholder")
    monkeypatch.setenv("CODEX_MODEL", "gpt-6.3-astra")

    def respond(request, timeout):
        calls.append(request)
        part = {"type": "output_text", "text": json.dumps(DATA["model"])}
        message = {"type": "message", "content": [part]}
        return BytesIO(json.dumps({"status": "completed", "output": [message]}).encode())

    monkeypatch.setattr(digest.urllib.request, "urlopen", respond)
    rows = [
        entry(body="private-body", comments=["private-comment"]),
        entry(number=42, reviews=[BOT | {"body": "private-review"}]),
        entry(number=43, title="private-other", reviews=[OWNER]),
    ]
    assert list(digest.rank(rows)) == [42, 41]
    (request,) = calls
    assert request.full_url == "http://127.0.0.1:8787/openai/v1/responses"
    payload = json.loads(request.data)
    assert payload["tools"] == [] and payload["tool_choice"] == "none"
    assert payload["model"] == "gpt-6.3-astra"
    assert payload["text"]["format"]["strict"]
    assert "private-" not in payload["input"]
    assert "crates/worker/src/lib.rs" in payload["input"]


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (TimeoutError("private-url"), "TimeoutError"),
        (HTTPError("private-url", 400, "private-reason", None, None), "HTTP 400"),
        (BytesIO(b'{"status":"completed","output":[]}'), "ValueError"),
    ],
)
def test_ranking_falls_back_with_a_safe_reason(monkeypatch, capsys, result, reason):
    request = Mock(side_effect=[result])
    monkeypatch.setattr(digest.urllib.request, "urlopen", request)
    monkeypatch.delenv("AI_KEY_PROXY", raising=False)
    assert digest.rank([entry()]) == {}
    request.assert_not_called()
    monkeypatch.setenv("AI_KEY_PROXY", "http://127.0.0.1:8787")
    monkeypatch.setenv("OPENAI_PLACEHOLDER_KEY", "placeholder")
    monkeypatch.setenv("CODEX_MODEL", "gpt-6.3-astra")
    ranking = digest.rank([entry()])
    assert ranking == {}
    assert "Keep A &amp; B" in digest.render([entry()], ranking)[0]
    request.assert_called_once()
    log = capsys.readouterr().err
    assert reason in log and "Using titles" in log
    assert "private-" not in log


@pytest.mark.parametrize("setting", ["CODEX_MODEL", "OPENAI_PLACEHOLDER_KEY"])
def test_missing_ranking_configuration_names_the_setting(monkeypatch, capsys, setting):
    request = Mock()
    monkeypatch.setattr(digest.urllib.request, "urlopen", request)
    monkeypatch.setenv("AI_KEY_PROXY", "http://127.0.0.1:8787")
    monkeypatch.setenv("CODEX_MODEL", "gpt-6.3-astra")
    monkeypatch.delenv(setting, raising=False)
    assert digest.rank([entry()]) == {}
    request.assert_not_called()
    assert setting in capsys.readouterr().err


@pytest.fixture
def preview(monkeypatch):
    lookups = []

    def github(query, *, expression):
        assert "object(expression:" in query
        oid, path = expression.split(":")
        assert path == ".github/CODEOWNERS"
        lookups.append(oid)
        return {"object": {"text": CODEOWNERS[oid]}}

    monkeypatch.setattr(digest, "graphql", github)
    clock = Mock(wraps=datetime)
    clock.now.return_value = NOW
    monkeypatch.setattr(digest, "datetime", clock)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("AI_KEY_PROXY", raising=False)
    return lookups


def test_approvals_use_codeowners_once_per_base_commit(preview, monkeypatch, capsys):
    approval = OWNER | {"author": {"__typename": "User", "login": "hello-alexmcc"}}
    pull = DATA["pull"] | {
        "files": [{"path": "crates/tokenizer/src/lib.rs"}],
        "reviews": [approval],
    }
    release = pull | {"baseRefName": "release/1.16", "baseRefOid": "release123"}
    pulls = [pull, release | {"number": 42}, release | {"number": 43, "baseRefName": "main"}]
    monkeypatch.setattr(digest, "collect", lambda: pulls)
    digest.main(["--dry-run"])
    text = capsys.readouterr().out
    assert "|#41>" not in text and "|#42>" in text and "|#43>" in text
    assert "1 other open PR" in text
    assert preview == ["main123", "release123"]


def test_preview_writes_the_same_digest_as_markdown_and_slack(
    preview, monkeypatch, capsys, tmp_path
):
    pulls = [DATA["pull"] | changes for changes in DATA["preview"]]
    pulls[3]["reviews"] = [BOT]
    monkeypatch.setattr(digest, "collect", lambda: pulls)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    digest.main(["--dry-run"])
    text = capsys.readouterr().out
    assert len(text.splitlines()) == 10
    assert "Unlisted" not in text and "1 other open PR" in text
    assert text.index(OUTSIDE) < text.index(READY) < text.index(WAITING) < text.index(STALE)
    assert (
        "*critical* Validate scopes" in text
        and "**critical** Validate scopes" in summary.read_text()
    )
    assert "[#44](https://github.com/smg-project/smg/pull/44)" in summary.read_text()
    monkeypatch.setattr("sys.stdin", StringIO(text))
    monkeypatch.setenv("SLACK_SIG_SMG_WEBHOOK_URL", "https://hooks.slack.com/services/test")
    send = Mock(return_value=BytesIO(b"ok"))
    monkeypatch.setattr(digest.urllib.request, "urlopen", send)
    digest.main(["--post"])
    send.assert_called_once()
    payload = json.loads(send.call_args.args[0].data)
    assert payload["text"] == text.rstrip() and not payload["unfurl_links"]


def test_missing_webhook_and_dry_run_do_not_post_and_errors_hide_the_url(
    preview, monkeypatch, capsys
):
    calls = []

    def fail(request, timeout):
        calls.append(json.loads(request.data))
        raise OSError(request.full_url)

    monkeypatch.setattr(digest.urllib.request, "urlopen", fail)
    monkeypatch.setattr(digest, "collect", lambda: [DATA["pull"]])
    monkeypatch.setattr("sys.stdin", StringIO("test"))
    monkeypatch.setenv("SLACK_SIG_SMG_WEBHOOK_URL", "")
    digest.main(["--post"])
    monkeypatch.setenv("SLACK_SIG_SMG_WEBHOOK_URL", "https://hooks.slack.com/services/secret")
    digest.main(["--dry-run"])
    assert not calls
    with pytest.raises(SystemExit) as error:
        digest.main(["--post"])
    out, err = capsys.readouterr()
    assert "secret" not in out + err + str(error.value)
    assert calls[0]["text"] == "test"


def test_workflow_has_only_scheduled_and_manual_read_access_and_scopes_the_webhook():
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/pr-digest.yml").read_text())
    assert set(workflow[True]) == {"schedule", "workflow_dispatch"}
    assert workflow[True]["schedule"] == [{"cron": "0 16 * * 1,3,5"}]
    assert workflow[True]["workflow_dispatch"]["inputs"]["dry_run"]["type"] == "boolean"
    (job,) = workflow["jobs"].values()
    assert job["runs-on"] == "${{ vars.SMG_RUNNER_CPU || 'k8s-runner-cpu' }}"
    assert workflow["permissions"] == {}
    assert job["permissions"] == dict.fromkeys(
        ("contents", "checks", "statuses", "issues", "pull-requests"), "read"
    )
    steps = job["steps"]
    assert steps[0]["uses"] == "actions/checkout@v7"
    assert steps[0]["with"]["persist-credentials"] is False
    assert str(workflow).count("secrets.") == 1
    review = yaml.safe_load((root / ".github/workflows/codex-code-review.yml").read_text())
    for key in ("AI_KEY_PROXY", "OPENAI_PLACEHOLDER_KEY", "CODEX_MODEL"):
        assert steps[-2]["env"][key] == review["env"][key]
    assert "secrets.SLACK_SIG_SMG_WEBHOOK_URL" in str(steps[-1]["env"])
    assert "!inputs.dry_run" in steps[-1]["if"]
