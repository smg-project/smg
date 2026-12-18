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


def rule(name):
    return {"parameters": {"requiredStatusChecks": [{"context": name}]}}


def test_a_required_job_that_has_not_reported_yet_is_not_a_pass():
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


def lists(outside, ready):
    """Outside rows count from 1 and ready rows from 101, critical rows first in each list."""
    rows = []
    for (critical, ordinary), start, association in ((outside, 1, "NONE"), (ready, 101, "MEMBER")):
        titles = ["fix!: urgent"] * critical + ["Tidy"] * ordinary
        rows += [
            entry(number=number, title=title, authorAssociation=association)
            for number, title in enumerate(titles, start)
        ]
    return rows


@pytest.mark.parametrize(
    ("outside", "ready", "unranked", "ranked"),
    [
        ((0, 36), (0, 6), (31, 6), (36, 1)),
        ((0, 36), (0, 36), (19, 18), (36, 1)),
        ((0, 6), (0, 36), (6, 31), (6, 31)),
        ((0, 30), (5, 30), (19, 18), (30, 7)),
        ((0, 19), (19, 0), (18, 19), (18, 19)),
        ((0, 5), (40, 0), (1, 36), (1, 36)),
    ],
)
def test_each_list_shows_its_first_row_then_critical_rows_then_the_rest(
    outside, ready, unranked, ranked
):
    """Lists hold (critical, ordinary) rows. Unranked lists take turns; ranked rows keep order."""
    rows = lists(outside, ready)
    for ranking, shown in (({}, unranked), ({row["number"]: "Tidy" for row in rows}, ranked)):
        for text in digest.render(rows, ranking):
            assert len(text.splitlines()) == 40
            assert tuple(section.count("/pull/") for section in text.split(READY)) == shown
            assert f"{len(rows) - sum(shown)} more omitted" in text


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
    assert len(calls) == 6


def details(path, cursor=None, *, change_type="MODIFIED", **changes):
    pr = DATA["pull"] | changes
    pr["files"] = page([{"path": path, "changeType": change_type}], cursor)
    pr["reviews"] = page(pr["reviews"])
    pr["statusCheckRollup"] = {"contexts": page(pr.pop("contexts"))}
    pr["baseRef"] = {"rules": page(pr.pop("rules")), "refUpdateRule": pr.pop("refUpdateRule")}
    return {"pullRequest": pr}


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


def files(*paths):
    return [{"path": path, "changeType": "MODIFIED"} for path in paths]


FINISH, DCO, OPTIONAL = DATA["pull"]["contexts"]
ONE_PAGE = {"contexts": [FINISH, DCO]}
RETARGET = {
    "baseRefName": "release/1.16",
    "baseRefOid": "release123",
    "files": files("first"),
    "rules": [rule("release")],
}


def github_over_time(*moments):
    """The nth query sees the nth moment, then the last. Pages hold two nodes, and like GitHub
    it lists at most 3,000 files."""
    queries = []

    def graphql(query, number, **cursors):
        moment = moments[min(len(queries), len(moments) - 1)]
        queries.append(cursors)
        pr = DATA["pull"] | moment
        changed = moment.get("changedFiles", len(pr["files"]))
        pr |= {"changedFiles": changed, "files": pr["files"][:3000]}
        for name in ("files", "reviews", "contexts", "rules"):
            start = int(cursors.get(name) or 0)
            end = start + 2
            pr[name] = page(pr[name][start:end], str(end) if end < len(pr[name]) else None)
        pr["statusCheckRollup"] = {"contexts": pr.pop("contexts")}
        pr["baseRef"] = {"rules": pr.pop("rules"), "refUpdateRule": pr.pop("refUpdateRule")}
        return {"pullRequest": pr}

    return graphql, queries


@pytest.mark.parametrize(
    ("moments", "group", "critical", "queries"),
    [
        pytest.param([ONE_PAGE], READY, False, 1, id="one query"),
        pytest.param([{}], READY, False, 4, id="pages a second read confirms"),
        pytest.param(
            [
                {"contexts": [FINISH, OPTIONAL, DCO | {"state": "PENDING"}]},
                {"contexts": [FINISH | {"status": "IN_PROGRESS"}, OPTIONAL, DCO]},
            ],
            None,
            False,
            6,
            id="a check reruns between pages",
        ),
        pytest.param(
            [
                {"contexts": [FINISH | {"status": "IN_PROGRESS"}, OPTIONAL | {"name": n}, DCO]}
                for n in range(20)
            ],
            None,
            False,
            4,
            id="checks still running",
        ),
        pytest.param(
            [{"updatedAt": f"2026-12-13T15:{n:02}:00Z"} for n in range(20)],
            READY,
            False,
            4,
            id="comments during the reads",
        ),
        pytest.param([{}, {"reviews": [BOT]}], WAITING, False, 4, id="a review between pages"),
        pytest.param([{"reviews": [BOT, OWNER, OWNER]}], WAITING, False, 4, id="paged reviews"),
        pytest.param([{}, {"rules": [rule("build")]}], None, False, 4, id="a rule between pages"),
        pytest.param(
            [
                {"files": files("a", "b", "c")},
                {"headRefOid": "new", "files": files("x.proto", "a")},
            ],
            READY,
            True,
            6,
            id="a push between pages",
        ),
        pytest.param(
            [{"files": files("a", "b", "c")}, RETARGET],
            None,
            True,
            6,
            id="a retarget between pages",
        ),
        pytest.param(
            [
                {},
                {},
                {"headRefOid": "new", "contexts": [FINISH, OPTIONAL, DCO | {"state": "PENDING"}]},
                {
                    "headRefOid": "new",
                    "contexts": [FINISH | {"status": "IN_PROGRESS"}, OPTIONAL, DCO],
                },
            ],
            None,
            False,
            8,
            id="a passing old head cannot confirm a rerun on a new head",
        ),
        pytest.param(
            [ONE_PAGE | {"changedFiles": 2}, ONE_PAGE | {"files": files("a", "crates/auth/b")}],
            READY,
            True,
            2,
            id="a short file listing",
        ),
        pytest.param(
            [{"files": files(*(f"docs/{n}.md" for n in range(3001))), "reviews": [OWNER]}],
            READY,
            True,
            3000,
            id="files GitHub does not list",
        ),
    ],
)
def test_a_pull_request_is_classified_from_one_settled_read(
    monkeypatch, moments, group, critical, queries
):
    """A read over several queries counts only when the next read agrees with it."""
    graphql, sent = github_over_time(*moments)
    monkeypatch.setattr(digest, "graphql", graphql)
    row = entry(**digest.pull_details(41))
    assert (row["group"], row["critical"], len(sent)) == (group, critical, queries)


@pytest.mark.parametrize("rename", [False, True], ids=["last page", "last rename lookup"])
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param({"headRefOid": "new"}, (READY, True), id="push"),
        pytest.param({"baseRefName": "topic"}, (READY, True), id="retarget"),
        pytest.param({"baseRefOid": "release123"}, (None, True), id="base advances"),
        pytest.param({"state": "MERGED"}, None, id="merged"),
        pytest.param({"state": "CLOSED"}, None, id="closed"),
        pytest.param({"isDraft": True}, None, id="draft"),
    ],
)
def test_a_change_during_the_confirming_read_restarts_or_skips_the_pull(
    monkeypatch, rename, change, expected
):
    if rename:
        rest = Mock(return_value=b'["docs/a","docs/old"]')
        monkeypatch.setattr(digest, "github", rest)

        def graphql(query, **variables):
            if rest.call_count < 2:
                return details("docs/a", change_type="RENAMED")
            return details("crates/protocols/a", reviews=[OWNER], **change)

    else:
        old = {"files": files("docs/a", "docs/b", "docs/c"), "reviews": [OWNER]}
        new = old | change | {"files": files("crates/protocols/a", "docs/b", "docs/c")}
        graphql, _ = github_over_time(old, old, old, new)
    monkeypatch.setattr(digest, "graphql", graphql)
    pr = digest.pull_details(41)
    if expected is None:
        assert pr is None
    else:
        row = entry(**pr)
        assert (row["group"], row["critical"]) == expected


@pytest.mark.parametrize(
    ("count", "base", "approvers", "group", "critical"),
    [
        (3000, "main123", ["slin1237"], None, False),
        (3001, "main123", ["slin1237", "key4ng"], READY, True),
        (3001, "main123", ["slin1237", "key4ng", "njhill"], None, True),
        (3001, "release123", ["slin1237"], None, True),
    ],
)
def test_unlisted_files_can_only_need_approval_from_an_uncovered_rule(
    count, base, approvers, group, critical
):
    reviews = [OWNER | {"author": {"__typename": "User", "login": name}} for name in approvers]
    row = entry(
        baseRefOid=base,
        changedFiles=count,
        files=files(*(f"docs/{n}.md" for n in range(3000))),
        reviews=reviews,
    )
    assert (row["group"], row["critical"], row["area"]) == (group, critical, "general")


@pytest.mark.parametrize(
    ("moments", "reason"),
    [
        pytest.param([{"changedFiles": 2}], r"Incomplete files \(1 of 2\)", id="stays short"),
        pytest.param(
            [{"files": files(f"docs/{n}.md")} for n in range(20)],
            "Changed",
            id="files change between reads",
        ),
        pytest.param(
            [{"headRefOid": f"head-{n}"} for n in range(20)],
            "Head or base changed",
            id="pushed on every page",
        ),
    ],
)
def test_a_read_that_never_settles_stops_the_digest(monkeypatch, moments, reason):
    monkeypatch.setattr(digest, "graphql", github_over_time(*moments)[0])
    with pytest.raises(RuntimeError, match=reason) as error:
        digest.pull_details(41)
    assert "#41" in str(error.value)


def test_rename_checks_both_owners_and_both_paths_for_critical_changes(monkeypatch):
    rename = DATA["rename"]
    api = Mock(
        side_effect=lambda *_, **__: details(
            rename["filename"], change_type="RENAMED", reviews=[OWNER]
        )
    )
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


@pytest.mark.parametrize(
    ("renames", "base"),
    [
        pytest.param(b'["moved.rs","x.proto"]', "release123", id="retargeted"),
        pytest.param(b'["other.rs","x.proto"]', "main123", id="missing rename"),
    ],
)
def test_a_changed_base_or_missing_rename_discards_the_old_paths(monkeypatch, renames, base):
    api = Mock(
        side_effect=[
            details("moved.rs", change_type="RENAMED"),
            details("new.rs", baseRefOid=base),
            details("new.rs", baseRefOid="release123"),
        ]
    )
    monkeypatch.setattr(digest, "graphql", api)
    monkeypatch.setattr(digest.subprocess, "check_output", Mock(return_value=renames))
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
