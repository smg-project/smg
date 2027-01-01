"""The launcher's two policy spec switches answer as the Rust CLI's do.

``--print-policy-spec`` prints the policy document that the routing options mean.
``--check-policy-spec`` says whether a start of the command line would take the
file of ``--policy-spec``. Neither starts anything. The answers are the gateway
library's own, the ones the binary gives: the same bytes on stdout, the same
``error:`` and ``WARNING:`` rows on stderr, and the exit codes 0, 1 and 2. A
refusal that a start would give keeps the launcher's own frame: a traceback that
ends in the start's sentence. Each line runs in a process of its own, as a user
runs it.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest
import yaml
from smg.smg_rs import Router as _Router

WORKER = ["--worker-urls", "http://worker-a:8000"]
# A start line that runs the spec file named behind it.
START = [*WORKER, "--grand-central", "on", "--policy-spec"]
ROUND_ROBIN_ROW = (
    '"round_robin": filter=["healthy", "not-overloaded", "not-tried"] score=[] pick="round-robin"'
)

# A spec with a hold: a written scheduler always enforces. A gateway takes it.
HOLDING = """apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics: [{ name: load.queued }, { name: sent.requests }]
    scheduler:
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
"""

# A spec that a start refuses: Grand Central's refusal names the kind it wrote.
REFUSED = """apiVersion: smg.policy/v1
generation: 1
profiles:
  round_robin:
    filter: [healthy, not-overloaded, not-tried]
    pick: round-robin
bindings:
  - match: {model: '*'}
    profile: round_robin
kind: PolicySpec
"""


def launcher(
    *line: str, env: dict[str, str] | None = None, cwd=None, stdout=subprocess.PIPE
) -> subprocess.CompletedProcess:
    """The launcher's whole answer to ``line``, by the image's entry point."""
    return subprocess.run(
        [sys.executable, "-m", "smg.launch_router", *line],
        stdout=stdout,
        stderr=subprocess.PIPE,
        check=False,
        text=True,
        timeout=60,
        env=env,
        cwd=cwd,
    )


def passes(path, row: str) -> str:
    return (
        f"Grand Central: the policy spec {path} passes this gateway's checks\n"
        "Grand Central: stages named by each profile\n"
        f"- {row}\n"
    )


@pytest.fixture(scope="module")
def printed() -> str:
    """The document of a round-robin line, as the launcher prints it."""
    answer = launcher(*WORKER, "--policy", "round_robin", "--print-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert "Traceback" not in answer.stderr and "error:" not in answer.stderr, answer.stderr
    return answer.stdout


@pytest.fixture
def spec(tmp_path):
    def write(words: str):
        path = tmp_path / "policy.yaml"
        path.write_text(words)
        return path

    return write


def test_the_print_is_the_document_alone(printed):
    # No banner and no log row stand on stdout: the whole of it reads as a spec.
    document = yaml.safe_load(printed)
    assert document["apiVersion"] == "smg.policy/v1"
    assert document["profiles"] and document["bindings"]


@pytest.mark.parametrize("interval_ms", [None, 1, 250, 30_000])
def test_printed_load_limits_use_default_reopen_at_any_poll_interval(capfd, interval_ms):
    router = _Router(
        worker_urls=[],
        print_policy_spec=True,
        worker_overload_protection=True,
        load_monitor_interval_ms=interval_ms,
    )
    router.start()
    document = yaml.safe_load(capfd.readouterr().out)
    limits = document["admissions"]["worker_load_single"]["load_limits"]["single"]
    assert len(limits) == 2
    assert all("reopen_at_percent" not in limit for limit in limits)


def test_printed_spec_tells_stated_thresholds_from_omitted(capfd):
    for kwargs, expected in [
        ({}, []),
        ({"worker_overload_waiting_requests": 8}, ["load.queued"]),
        ({"worker_overload_token_usage": 0.8}, ["load.active_kv_permille"]),
        ({"worker_overload_protection": True}, ["load.queued", "load.active_kv_permille"]),
    ]:
        _Router(worker_urls=[], print_policy_spec=True, **kwargs).start()
        document = yaml.safe_load(capfd.readouterr().out)
        if not expected:
            assert not document.get("admissions"), kwargs
            assert document["bindings"][0]["overload"]["enabled"] is False
        else:
            limits = document["admissions"]["worker_load_single"]["load_limits"]["single"]
            assert [entry["metrics"][0]["name"] for entry in limits] == expected, kwargs


def test_printing_without_thresholds_switches_off_controller_defaults(capfd):
    router = _Router(
        worker_urls=[],
        print_policy_spec=True,
        worker_overload_protection=False,
    )
    router.start()
    document = yaml.safe_load(capfd.readouterr().out)
    assert not document.get("admissions")
    assert document["bindings"]
    for binding in document["bindings"]:
        assert binding["overload"]["enabled"] is False
        assert "admission" not in binding


def test_explicit_none_disables_individual_signal_on_pd(capfd):
    from smg.router import Router
    from smg.router_args import RouterArgs

    pd = {
        "worker_urls": [],
        "pd_disaggregation": True,
        "prefill_urls": [("http://p:8000", None)],
        "decode_urls": ["http://d:8000"],
        "print_policy_spec": True,
    }
    for kwargs, expected_metrics in [
        ({}, ["load.queued", "load.active_kv_permille"]),
        ({"worker_overload_waiting_requests": None}, ["load.active_kv_permille"]),
        ({"worker_overload_token_usage": None}, ["load.queued"]),
        (
            {
                "worker_overload_waiting_requests": None,
                "worker_overload_token_usage": None,
            },
            [],
        ),
    ]:
        _Router(**pd, **kwargs).start()
        document = yaml.safe_load(capfd.readouterr().out)
        if not expected_metrics:
            assert not document.get("admissions"), kwargs
            assert all(b["overload"]["enabled"] is False for b in document["bindings"]), kwargs
        else:
            limits = document["admissions"]["worker_load_pd_pair"]["load_limits"]["prefill"]
            assert [entry["metrics"][0]["name"] for entry in limits] == expected_metrics, kwargs

    Router.from_args(RouterArgs(**pd, worker_overload_waiting_requests=None)).start()
    document = yaml.safe_load(capfd.readouterr().out)
    limits = document["admissions"]["worker_load_pd_pair"]["load_limits"]["prefill"]
    assert [entry["metrics"][0]["name"] for entry in limits] == ["load.active_kv_permille"]


def test_print_shed_only_warns_on_stderr_and_keeps_stdout_yaml_only(capfd):
    _Router(worker_urls=[], print_policy_spec=True, worker_overload_shed=True).start()
    captured = capfd.readouterr()
    document = yaml.safe_load(captured.out)
    assert not document.get("admissions")
    assert document["bindings"][0]["overload"] == {
        "enabled": False,
        "shed_when_all_vetoed": True,
    }
    assert "WARNING: Grand Central: --worker-overload-shed" in captured.err

    _Router(
        worker_urls=[],
        print_policy_spec=True,
        worker_overload_shed=True,
        worker_overload_protection=True,
    ).start()
    protected = capfd.readouterr()
    assert yaml.safe_load(protected.out)["admissions"]["worker_load_single"]
    assert protected.err == ""


def test_the_print_holds_the_schedulers_default_cap():
    # A start caps every tenant at the default class: the print states that cap.
    line = [*WORKER, "--policy", "round_robin", "--priority-scheduler-default-max-class"]
    answer = launcher(*line, "interactive", "--print-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert yaml.safe_load(answer.stdout)["tenants"]["*"]["max_priority"] == 100


def test_the_printed_document_passes_the_check_of_a_start_line(printed, spec):
    path = spec(printed)
    answer = launcher(*START, str(path), "--check-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout == passes(path, ROUND_ROBIN_ROW)


def test_the_passing_line_names_the_file_as_the_line_wrote_it(printed, tmp_path):
    # A relative path stays relative in the answer, as on the binary's line.
    (tmp_path / "policy.yaml").write_text(printed)
    answer = launcher(*START, "policy.yaml", "--check-policy-spec", cwd=tmp_path)
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout == passes("policy.yaml", ROUND_ROBIN_ROW)


@pytest.mark.parametrize(
    ("pick", "expected"),
    [("best", '"best"'), ("{best: {sample: 4}}", '{"best":{"sample":4}}')],
)
def test_a_check_shows_the_picker_and_starts_nothing(spec, pick, expected):
    # The port is held: a start of this line could not bind it.
    path = spec(HOLDING.replace("pick: best", f"pick: {pick}"))
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        port = str(held.getsockname()[1])
        bound = ["--host", "127.0.0.1", "--port", port]
        answer = launcher(*START, str(path), *bound, "--check-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout == passes(
        path,
        '"default": filter=["healthy", "not-overloaded", "not-tried"] '
        f'score=["least-load"] pick={expected}',
    )


def test_a_warning_of_a_start_is_a_warning_row_on_stderr(printed, spec):
    # A gateway of many routers serves pairs and encode requests too, and the
    # printed document binds single requests alone.
    path = spec(printed)
    answer = launcher(*START, str(path), "--enable-igw", "--check-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout == passes(path, ROUND_ROBIN_ROW)
    rows = [row for row in answer.stderr.splitlines() if row.startswith("WARNING: ")]
    assert len(rows) == 2, answer.stderr
    assert rows[0].startswith(
        "WARNING: Grand Central: the policy spec in force binds no plan for the requests"
    )
    assert rows[1].endswith("gateway ignores bindings[0].overload.enabled")


def test_a_spec_that_a_start_would_refuse_ends_in_the_starts_refusal(spec):
    path = spec(REFUSED)
    answer = launcher(*START, str(path), "--check-policy-spec")
    assert answer.returncode == 1, answer.stderr
    assert answer.stdout == ""
    # The launcher's own frame: a traceback that ends in the start's sentence,
    # which names what the document wrote.
    refusals = [row for row in answer.stderr.splitlines() if row.startswith("RuntimeError: ")]
    assert len(refusals) == 1, answer.stderr
    assert refusals[0].startswith("RuntimeError: Grand Central: "), answer.stderr
    assert '"PolicySpec"' in refusals[0], answer.stderr


def test_a_setting_no_document_says_is_one_error_row_and_a_failing_exit():
    # The document has no rank policy for grouped workers, so the minimum-tokens scheduler refuses.
    answer = launcher(
        "--prefill-dp-aware", "false", "--dp-minimum-tokens-scheduler", "--print-policy-spec"
    )
    assert answer.returncode == 1, answer.stderr
    assert answer.stdout == ""
    assert answer.stderr.startswith("error: dp_minimum_tokens_scheduler = true: "), answer.stderr
    assert "--grand-central off" in answer.stderr, answer.stderr
    assert "Traceback" not in answer.stderr


@pytest.mark.skipif(
    sys.platform not in {"linux", "darwin"},
    reason="controller address is supported only on Linux and macOS",
)
def test_the_print_under_a_controller_describes_the_warning_without_off():
    answer = launcher(
        "--grand-central-address",
        "ctrl:30100",
        "--enable-igw",
        "--pd-disaggregation",
        "--policy",
        "consistent_hashing",
        "--prefill-policy",
        "round_robin",
        "--decode-policy",
        "round_robin",
        "--routing-key-override",
        "--routing-key-headers",
        "x-other",
        "--print-policy-spec",
    )
    assert answer.returncode == 1, answer.stderr
    assert yaml.safe_load(answer.stdout)["apiVersion"] == "smg.policy/v1"
    assert "a start under a controller warns once" in answer.stderr, answer.stderr
    assert "501 no_policy_plan_for_model" in answer.stderr, answer.stderr
    assert "until the controller's first spec arrives" in answer.stderr, answer.stderr
    assert "--grand-central off" not in answer.stderr, answer.stderr
    assert "refuses these flags" not in answer.stderr, answer.stderr

    refused = launcher(
        "--grand-central",
        "off",
        "--grand-central-address",
        "ctrl:30100",
        "--print-policy-spec",
    )
    assert refused.returncode == 1, refused.stderr
    assert refused.stdout == "", refused.stdout
    assert "grand_central_address" in refused.stderr, refused.stderr
    assert "set --grand-central on" in refused.stderr, refused.stderr


@pytest.mark.parametrize("source", ["flag", "environment"])
def test_the_print_reads_no_secret(source):
    # A start refuses this line at the key file it cannot read.
    missing = "/nonexistent/smg-api-key"
    line = ["--api-key-file", missing] if source == "flag" else []
    env = {**os.environ, "SMG_API_KEY_FILE": missing} if source == "environment" else None
    answer = launcher(*line, "--print-policy-spec", env=env)
    assert answer.returncode == 0, answer.stderr
    assert yaml.safe_load(answer.stdout)["apiVersion"] == "smg.policy/v1"


@pytest.mark.parametrize("source", ["flag", "environment"])
def test_the_print_takes_a_line_of_a_redis_store(source):
    # A start of this line takes it: the store is no part of the print.
    url = "redis://cache:6379"
    line = ["--history-backend", "redis"]
    line += ["--redis-url", url] if source == "flag" else []
    env = {**os.environ, "SMG_REDIS_URL": url} if source == "environment" else None
    answer = launcher(*line, "--print-policy-spec", env=env)
    assert answer.returncode == 0, answer.stderr
    assert yaml.safe_load(answer.stdout)["apiVersion"] == "smg.policy/v1"


def test_the_print_reads_no_storage_schema(printed, tmp_path):
    missing = tmp_path / "missing.yaml"
    answer = launcher(
        *WORKER, "--policy", "round_robin", "--schema-config", str(missing), "--print-policy-spec"
    )
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout == printed


def test_the_print_validates_static_workers_alongside_discovery():
    discovery = ["--discovery-provider", "file", "--discovery-file", "workers.json"]
    answer = launcher(*discovery, "--worker-urls", "bad-url", "--print-policy-spec")
    assert answer.returncode == 1, answer.stderr
    assert answer.stdout == ""
    assert answer.stderr.startswith("error: Invalid value for field 'worker_url'"), answer.stderr
    assert "Traceback" not in answer.stderr

    answer = launcher(*discovery, *WORKER, "--print-policy-spec")
    assert answer.returncode == 0, answer.stderr
    assert yaml.safe_load(answer.stdout)["apiVersion"] == "smg.policy/v1"


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux /dev/full")
def test_the_print_reports_a_failed_stdout_write():
    with open("/dev/full", "wb") as full:
        answer = launcher(*WORKER, "--print-policy-spec", stdout=full)
    assert answer.returncode == 1, answer.stderr
    assert answer.stderr.startswith("error: failed to write policy spec"), answer.stderr
    assert len(answer.stderr.splitlines()) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux /dev/full")
def test_the_check_returns_a_write_error_to_the_launcher(spec):
    with open("/dev/full", "wb") as full:
        answer = launcher(*START, str(spec(HOLDING)), "--check-policy-spec", stdout=full)
    assert answer.returncode == 1, answer.stderr
    assert "RuntimeError: failed to write policy spec check:" in answer.stderr, answer.stderr


def test_the_print_refuses_buckets_that_a_start_refuses(capfd):
    answer = launcher(*WORKER, "--prometheus-duration-buckets", "2", "1", "--print-policy-spec")
    assert answer.returncode == 1, answer.stderr
    assert answer.stdout == ""
    assert answer.stderr == (
        "error: Invalid value for field 'prometheus_duration_buckets': "
        "2 1 - bucket bounds must ascend strictly\n"
    )

    router = _Router(worker_urls=[], print_policy_spec=True, prometheus_duration_buckets=[2, 1])
    with pytest.raises(SystemExit) as refused:
        router.start()
    assert refused.value.code == 1
    assert capfd.readouterr() == ("", answer.stderr)


@pytest.mark.parametrize(
    "line",
    [
        ["--check-policy-spec"],
        ["--print-policy-spec", "--check-policy-spec"],
        ["--print-policy-spec", "--policy-spec", "policy.yaml"],
    ],
)
def test_a_line_the_parser_refuses_is_exit_two(line):
    answer = launcher(*line)
    assert answer.returncode == 2
    assert answer.stdout == ""
    assert "policy-spec" in answer.stderr


def test_a_host_that_builds_the_router_itself_meets_the_same_rules(tmp_path):
    file = str(tmp_path / "policy.yaml")
    with pytest.raises(ValueError, match="print_policy_spec prints the document"):
        _Router(worker_urls=[], print_policy_spec=True, policy_spec=file).start()
    with pytest.raises(ValueError, match="print_policy_spec prints the document"):
        _Router(worker_urls=[], print_policy_spec=True, check_policy_spec=True).start()
    with pytest.raises(ValueError, match="check_policy_spec needs policy_spec"):
        _Router(worker_urls=["http://w:8000"], check_policy_spec=True).start()


def test_a_host_print_reads_no_key_file(capfd):
    # A start of these keywords refuses the key file it cannot read.
    router = _Router(worker_urls=[], print_policy_spec=True, api_key_file="/nonexistent/key")
    router.start()
    assert yaml.safe_load(capfd.readouterr().out)["apiVersion"] == "smg.policy/v1"


def test_a_host_print_ignores_a_schema_that_check_rejects(tmp_path, capfd, spec):
    schema = tmp_path / "schema.yaml"
    schema.write_text("[")
    settings = dict(worker_urls=["http://w:8000"], schema_config=str(schema))
    _Router(**settings, print_policy_spec=True).start()
    assert yaml.safe_load(capfd.readouterr().out)["apiVersion"] == "smg.policy/v1"

    check = _Router(
        **settings, grand_central="on", policy_spec=str(spec(HOLDING)), check_policy_spec=True
    )
    with pytest.raises(ValueError, match="Failed to parse schema config file"):
        check.start()
