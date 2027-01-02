#!/usr/bin/env bash
# The Rust test shards of the PR Test (SMG) workflow: one place for what each
# shard builds and runs, so the workflow's rust-tests job, the Rust Cache
# Warmer and a developer's shell run the same commands.
#
#   ci_rust_tests.sh list                  the shard table: shard, path filter, extra setup, test timeout
#   ci_rust_tests.sh matrix <changes> <all> the job matrix (JSON) for the filters in <changes> (a JSON list of
#                                          filter names), or for every shard when <all> is "true"
#   ci_rust_tests.sh packages <shard>      the workspace packages a shard tests
#   ci_rust_tests.sh commands <shard>      the shard's cargo test invocations, one per line
#   ci_rust_tests.sh build <shard>         compile the shard's tests (cargo test --no-run)
#   ci_rust_tests.sh run <shard>           run the shard's tests
#   ci_rust_tests.sh lint <leg>            one lint configuration: all-features (clippy with every feature, then
#                                          Grand Central's rustdoc with its private items and the workspace's,
#                                          both under -D warnings), provider-subsets (self-hosted and
#                                          anthropic-only), default-build (compiles without OpenCV)
#   ci_rust_tests.sh check                 verify shard ownership of workspace packages and gateway test binaries
#
# A shard groups crates with a common dependency closure, and the workflow
# runs a shard only when a pull request touches a path that can change what
# it tests (the rust-* filters of detect-changes in pr-test-rust.yml;
# scripts/tests/test_ci_rust_tests.py checks those filters against the
# manifests). The gateway's integration test binaries, harness unit tests, and
# doctests share one Rust cache restore and one `smg` rlib build. Its unit tests
# run in their own shard without compiling the `smg` rlib.
#
# The --features of a shard reproduce the feature set the crate's tests had
# under the whole-workspace `cargo test` (where the gateway's dependencies
# unify them): the protocol crate's axum surface, the provider routers, the
# storage hooks of the WASM crate, the mock engine of the ZMQ client.
set -euo pipefail
# Command substitutions keep -e, so a failure inside $(...) (a cargo metadata
# call) fails the caller's assignment instead of shrinking a shard silently.
shopt -s inherit_errexit

# shard | path filter | extra setup (comma-separated: golden, ffmpeg, turbojpeg, postgres, wasm-fixtures, policy-guest, policy-import, nextest) | test step timeout (minutes)
SHARDS='
gateway-unit rust-gateway    ffmpeg                 20
gateway-integration rust-gateway-integration nextest 20
bindings     rust-bindings   -                      20
tokenizer    rust-tokenizer  nextest                20
multimodal   rust-multimodal golden,ffmpeg,turbojpeg,nextest 20
symphony     rust-symphony   nextest                20
agentic      rust-agentic    postgres,wasm-fixtures 20
protocols    rust-protocols  -                      20
engine       rust-engine     nextest                20
kv           rust-kv         nextest                20
grand-central rust-grand-central policy-guest,nextest 20
grand-central-subsets rust-grand-central-subsets -  20
grand-central-example rust-grand-central-example policy-import 20
'

shard_table() {
    printf '%s\n' "$SHARDS" | sed '/^[[:space:]]*$/d'
}

shard_row() {
    local shard=$1
    shard_table | awk -v s="$shard" '$1 == s' | grep . || {
        echo "ci_rust_tests.sh: unknown shard '$shard' (see: $0 list)" >&2
        exit 2
    }
}

# The packages a shard tests (static: no cargo needed).
packages_of() {
    case "$1" in
        gateway-unit) echo smg ;;
        gateway-integration) echo smg smg-gateway-tests smg-test-harness ;;
        bindings)   echo smg-python ;;
        tokenizer)  echo llm-tokenizer ;;
        multimodal) echo llm-multimodal ;;
        symphony)   echo smg-symphony smg-response-template ;;
        agentic)    echo data-connector smg-mcp smg-wasm wfaas ;;
        protocols)  echo openai-protocol smg-worker smg-external-router smg-service-discovery smg-gateway-api smg-auth smg-rl smg-client openapi-gen ;;
        engine)     echo smg-grpc-client engine-zmq-client engine-zmq-adapter engine-servicer mock-worker gateway-perf grand-central-perf gateway-e2e ;;
        kv)         echo kv-index smg-mesh smg-mm-rdma ;;
        grand-central) echo smg-grand-central ;;
        grand-central-subsets) echo smg-grand-central ;;
        grand-central-example) echo grand-central-example ;;
        *) shard_row "$1" >/dev/null ;;
    esac
}

# The workspace's package metadata, read once per invocation: the dispatcher
# at the end fills it (load_metadata) before a mode that expands it. The
# callers read it on the left side of a pipeline, a subshell, so a fill made
# there would not outlive the call; the fallback below only covers a caller
# the dispatcher did not foresee.
METADATA=
load_metadata() {
    METADATA=$(cargo metadata --no-deps --format-version 1 --locked)
}
metadata() {
    [ -n "$METADATA" ] || load_metadata
    printf '%s' "$METADATA"
}

# The integration test targets of a package, sorted, one per line.
test_targets() {
    metadata | python3 -c '
import json, sys
pkg = sys.argv[1]
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == pkg:
        for name in sorted(t["name"] for t in p["targets"] if "test" in t["kind"]):
            print(name)
' "$1"
}

# The shard's cargo test invocations: "<cargo test arguments> [:: <test binary arguments>]".
commands_of() {
    local shard=$1
    case "$shard" in
        gateway-unit)
            # The lib's unit tests alone (no `smg` rlib build needed). The command
            # line's cases run with the library, and neither executable builds a
            # test harness (their manifest entries say test = false).
            echo "-p smg --lib --features smg/gateway-api" ;;
        gateway-integration)
            local selectors
            selectors=$(test_targets smg-gateway-tests | sed 's/^/ --test /' | tr -d '\n')
            [ -n "$selectors" ] || { echo "no gateway integration test targets" >&2; exit 2; }
            # One invocation for both packages: on its own, the harness's `-p` would unify the gateway
            # down to the harness's feature set and build the gateway lib a second time.
            echo "-p smg-gateway-tests -p smg-test-harness --lib$selectors"
            # Doctests require the `smg` rlib, which this shard already builds (gateway-unit never builds it).
            # Enabling `test-util` matches the feature set unified above so rustdoc reuses that rlib.
            echo "-p smg --doc --features smg/test-util" ;;
        bindings)
            echo "-p smg-python" ;;
        tokenizer)
            echo "-p llm-tokenizer"
            echo "-p llm-tokenizer --features tokenizers-v1" ;;
        multimodal)
            echo "-p llm-multimodal" ;;
        symphony)
            # Nothing else in the shard depends on the template crate, so its feature set here is exactly
            # its symphony feature: a second invocation of it alone would build and run the same units again.
            echo "-p smg-symphony -p smg-response-template --features smg-response-template/symphony" ;;
        agentic)
            echo "-p data-connector -p smg-mcp -p smg-wasm -p wfaas --features smg-wasm/storage-hooks"
            # Opt-in (#[ignore]) cases against the database the workflow creates for the job.
            echo "-p data-connector --test postgres_integration --test conformance :: --ignored --test-threads=1" ;;
        protocols)
            echo "-p openai-protocol -p smg-worker -p smg-external-router -p smg-service-discovery -p smg-gateway-api -p smg-auth -p smg-rl -p smg-client -p openapi-gen --features openai-protocol/axum,smg-worker/runtime,smg-worker/workflow,smg-external-router/openai,smg-external-router/anthropic,smg-external-router/gemini,smg-service-discovery/consul,smg-service-discovery/file,smg-service-discovery/kubernetes,smg-service-discovery/slurm,smg-gateway-api/kubernetes"
            # The discovery crate with no provider built: its shared cases, and the refusal of
            # each provider's settings.
            echo "-p smg-service-discovery"
            # The Gateway API crate without its Kubernetes controller: the pure compiler and matcher.
            echo "-p smg-gateway-api --no-default-features" ;;
        engine)
            # `engine-port` and the `test-util` features are on for engine-port, `in_memory_transport`,
            # `in_process_servicer`, and `bind_observer`: no package of the shard asks for them, so
            # nothing else would turn them on.
            echo "-p smg-grpc-client -p engine-zmq-client -p engine-zmq-adapter -p engine-servicer -p mock-worker -p gateway-perf -p grand-central-perf -p gateway-e2e --features engine-zmq-client/mock-engine,smg-grpc-client/engine-port,smg-grpc-client/test-util,engine-servicer/test-util,engine-zmq-adapter/test-util" ;;
        kv)
            echo "-p kv-index -p smg-mesh -p smg-mm-rdma" ;;
        grand-central)
            # Every controller feature together (including `discovery`, matching the stock
            # controller image): runs all unit tests, integration targets (including
            # `faults::join_leave`), and doctests once under nextest.
            echo "-p smg-grand-central --features smg-grand-central/follower,smg-grand-central/controller,smg-grand-central/discovery,smg-grand-central/kubernetes,smg-grand-central/worker-host" ;;
        grand-central-subsets)
            # The Grand Central crate's library without `discovery`, under `controller`:
            # verifies the `not(feature = "discovery")` paths compile and runs the refusal
            # case without re-running the whole library test suite.
            echo "-p smg-grand-central --lib --features smg-grand-central/controller :: --exact service::controller::run::tests::a_build_without_discovery_refuses_its_flags"
            # The Grand Central crate's case for a host that builds the `operator` feature alone.
            # The grand-central shard turns the controller on, so that case would never run as such a host builds it.
            echo "-p smg-grand-central --no-default-features --features operator --test operator_door"
            # The Grand Central crate's library as a host in process builds it: `worker-host` without the
            # controller. The grand-central shard turns the controller on, so that build would never be made.
            echo "-p smg-grand-central --lib --no-default-features --features worker-host" ;;
        grand-central-example)
            echo "-p grand-central-example" ;;
        *) shard_row "$shard" >/dev/null ;;
    esac
}

# nextest can overlap binaries. The gateway selects its library and all
# integration tests together; explicit --lib/--test selectors elsewhere each run one binary.
multiple_targets() {
    case " $2 " in
        *" --doc "*) return 1 ;;
        *" --lib "*|*" --test "*) [ "$1" = gateway-integration ] ;;
        *) return 0 ;;
    esac
}

# Cold builds whose tests run trivially fast (or never run, as in lint) pay
# minutes to optimize dependencies and build scripts. Pass --config after the
# subcommand: `cargo --config ... <external-subcmd>` drops the flags before
# invoking external subcommands like `cargo-clippy`.
DEV_OPT0_CFG=(
    --config 'profile.dev.package."*".opt-level=0'
    --config 'profile.dev.build-override.opt-level=0'
)
MULTIMODAL_OPT_CFG=(
    --config 'profile.dev.package.llm-multimodal.opt-level=1'
)

run_commands() {
    local shard=$1 mode=$2 line cargo_args test_args commands needs status=0
    local cfg=()
    case "$shard" in
        # Cold shards whose build dwarfs their test run: optimizing dependencies
        # and build scripts costs minutes of build to save seconds of tests.
        bindings|protocols|grand-central-subsets)
            cfg=("${DEV_OPT0_CFG[@]}") ;;
        # Workspace crates default to opt-level 0 in [profile.dev]; opt-level 1
        # on llm-multimodal speeds its pixel and resampling test loops ~10x.
        multimodal)
            cfg=("${MULTIMODAL_OPT_CFG[@]}") ;;
    esac
    needs=$(shard_row "$shard" | awk '{print $3}')
    # Assigned first: a process substitution would hide a failure of commands_of.
    commands=$(commands_of "$shard")
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        cargo_args=${line%% :: *}
        test_args=
        [ "$line" != "$cargo_args" ] && test_args=${line#* :: }
        if [ "$mode" = build ]; then
            # Doc tests compile when they run; cargo refuses --doc with --no-run.
            case " $cargo_args " in *" --doc "*) continue ;; esac
            # shellcheck disable=SC2086
            (set -x; cargo test ${cfg[@]+"${cfg[@]}"} $cargo_args --no-run)
        # A Grand Central rerun, on or off, changes only the contexts
        # `smg-test-harness` builds; doctests build none, so skip them on that pass.
        elif [[ ${SMG_TEST_GRAND_CENTRAL:-} == on || ${SMG_TEST_GRAND_CENTRAL:-} == off ]] &&
                [[ " $cargo_args " == *" --doc "* ]]; then
            continue
        # A shard names several binaries per invocation and may run several
        # invocations: without --no-fail-fast cargo stops at the first binary that
        # fails, and under the script's errexit a failed invocation would end this
        # function before the next one, so a red early in the shard would hide the
        # results after it. Every binary of every invocation runs; the status of a
        # failed one is kept and returned at the end, so the shard still fails
        # when any binary did.
        elif [ -n "$test_args" ]; then
            # shellcheck disable=SC2086
            (set -x; cargo test --no-fail-fast ${cfg[@]+"${cfg[@]}"} $cargo_args -- $test_args) || status=$?
        elif [[ ${SMG_CI_NEXTEST:-} == 1 && ,$needs, == *,nextest,* ]] &&
                multiple_targets "$shard" "$cargo_args"; then
            # nextest schedules across binaries and needs the runner's thread cap explicitly.
            # shellcheck disable=SC2086
            (set -x; cargo nextest run --no-fail-fast --test-threads="${RUST_TEST_THREADS:-num-cpus}" ${cfg[@]+"${cfg[@]}"} $cargo_args) || status=$?
            # Restore Cargo's implicit doctests. The gateway has its own --doc invocation.
            if [ "$shard" != gateway-integration ]; then
                # shellcheck disable=SC2086
                (set -x; cargo test --no-fail-fast --doc ${cfg[@]+"${cfg[@]}"} $cargo_args) || status=$?
            fi
        else
            # shellcheck disable=SC2086
            (set -x; cargo test --no-fail-fast ${cfg[@]+"${cfg[@]}"} $cargo_args) || status=$?
        fi
    done <<< "$commands"
    return "$status"
}

# Every set of the discovery crate's four provider features but the empty one, a comma list
# a line, and each set that does not hold the file provider once more with the directory
# watch (`file` names `fs-watch`): the 23 distinct builds a host can name.
discovery_feature_sets() {
    local mask features
    for mask in $(seq 0 15); do
        features=""
        [ $((mask & 1)) -eq 0 ] || features="consul"
        [ $((mask & 2)) -eq 0 ] || features="${features:+$features,}file"
        [ $((mask & 4)) -eq 0 ] || features="${features:+$features,}kubernetes"
        [ $((mask & 8)) -eq 0 ] || features="${features:+$features,}slurm"
        [ -z "$features" ] || echo "$features"
        [ $((mask & 2)) -ne 0 ] || echo "${features:+$features,}fs-watch"
    done
}

lint() {
    # Cold lint runs never execute tests or benchmarks; disabling dependency and
    # build-override optimization cuts cold clippy wall-clock by ~35% while
    # keeping check, clippy, and rustdoc on one shared dev profile.
    local cfg=("${DEV_OPT0_CFG[@]}")
    case "$1" in
        all-features)
            # Keep smg-grand-central's unit-test clippy pass separate from the rest of
            # the workspace so it does not overlap smg's targets in peak memory.
            (set -x; cargo clippy "${cfg[@]}" --workspace --exclude smg-grand-central --all-targets --all-features -- -D warnings)
            (set -x; cargo clippy "${cfg[@]}" -p smg-grand-central --all-targets --all-features -- -D warnings)
            # Grand Central's docs with its private items: a link in a private item's page is read here alone.
            (set -x; RUSTDOCFLAGS='-D warnings' cargo doc "${cfg[@]}" -p smg-grand-central --no-deps --all-features --document-private-items)
            # The workspace's public documentation, every feature on, builds without a warning,
            # so a moved or renamed item cannot leave a dangling or private link behind.
            (set -x; RUSTDOCFLAGS='-D warnings' cargo doc "${cfg[@]}" --workspace --no-deps --all-features) ;;
        # Meaningful only because `smg-gateway-tests`, `smg-gateway-benches`, and
        # `smg-test-harness` disable `smg`'s default features; see
        # model_gateway/integration/Cargo.toml and model_gateway/benches/Cargo.toml.
        # Both subsets share one target directory so the second pass reuses
        # compiled dependencies instead of spinning up a second cold runner.
        provider-subsets)
            (set -x; cargo clippy "${cfg[@]}" -p smg -p smg-gateway-tests -p smg-gateway-benches -p smg-external-router --no-default-features --features smg/grpc-client,smg/jemalloc-stats,smg-gateway-tests/grpc-client,smg-gateway-tests/jemalloc-stats,smg-gateway-benches/grpc-client,smg-gateway-benches/jemalloc-stats --all-targets -- -D warnings)
            (set -x; cargo clippy "${cfg[@]}" -p smg -p smg-gateway-tests -p smg-gateway-benches -p smg-external-router --no-default-features --features smg/grpc-client,smg/jemalloc-stats,smg/provider-anthropic,smg-gateway-tests/grpc-client,smg-gateway-tests/jemalloc-stats,smg-gateway-tests/provider-anthropic,smg-gateway-benches/grpc-client,smg-gateway-benches/jemalloc-stats,smg-gateway-benches/provider-anthropic --all-targets -- -D warnings) ;;
        # The default feature set needs no OpenCV: run where the OpenCV libraries are not installed.
        default-build)
            (set -x; cargo check "${cfg[@]}" -p llm-multimodal)
            # Standalone consumers that resolve model files themselves build without `hf-hub`.
            (set -x; cargo check "${cfg[@]}" -p llm-multimodal --no-default-features --all-targets)
            # The discovery crate builds each provider under a feature of its own, and a host
            # names the ones it runs: with none, under every set of them, and with the test
            # helpers alone, nothing is left unused and no lint reads one set apart.
            (set -x; cargo clippy "${cfg[@]}" -p smg-service-discovery --all-targets -- -D warnings)
            for features in $(discovery_feature_sets) test-util; do
                (set -x; cargo clippy "${cfg[@]}" -p smg-service-discovery --features "$features" --all-targets -- -D warnings)
            done
            # The `engine` shard and the all-features leg build engine-servicer's tests with
            # `test-util` on; this is where they build and lint without it.
            (set -x; cargo clippy "${cfg[@]}" -p engine-servicer --all-targets -- -D warnings)
            # The Grand Central crate's `operator` feature is what a host calls in its own process. It
            # builds with no controller behind it, and nothing of it is left unused there.
            (set -x; cargo clippy "${cfg[@]}" -p smg-grand-central --no-default-features --features operator --all-targets -- -D warnings)
            # The Grand Central crate's `follower` feature is what the gateway builds the crate with:
            # no controller, and every target lints clean under it.
            (set -x; cargo clippy "${cfg[@]}" -p smg-grand-central --no-default-features --features follower --all-targets -- -D warnings)
            (set -x; cargo check "${cfg[@]}" --manifest-path bindings/python/Cargo.toml) ;;
        *) echo "ci_rust_tests.sh: unknown lint leg '$1' (all-features, provider-subsets, default-build)" >&2; exit 2 ;;
    esac
}

matrix() {
    local changes=$1 all=$2
    shard_table | python3 -c '
import json, sys
changes = set(json.loads(sys.argv[1] or "[]"))
every = sys.argv[2] == "true"
rows = []
for line in sys.stdin:
    shard, filt, needs, timeout = line.split()
    if every or filt in changes:
        rows.append({"shard": shard, "filter": filt, "needs": "" if needs == "-" else needs, "test_timeout": int(timeout)})
print(json.dumps(rows, separators=(",", ":")))
' "$changes" "$all"
}

check() {
    local shard status=0 members gateway smg_tests smg_benches bench_only_non_benches
    # Query metadata before the pipeline below: `... || status=$?` disables
    # errexit inside a pipeline, so a failing reader there would print empty
    # output and could let a bad target slip past the check.
    members=$(metadata | python3 -c 'import json,sys; print(" ".join(sorted(p["name"] for p in json.load(sys.stdin)["packages"])))') || return $?
    gateway=$(test_targets smg-gateway-tests | tr '\n' ' ') || return $?
    smg_tests=$(test_targets smg | tr '\n' ' ') || return $?
    smg_benches=$(metadata | python3 -c '
import json, sys
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == "smg":
        print(" ".join(sorted(t["name"] for t in p["targets"] if "bench" in t["kind"])))
') || return $?
    bench_only_non_benches=$(metadata | python3 -c '
import json, sys
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == "smg-gateway-benches":
        bad = sorted(
            t["name"]
            + "("
            + ",".join(t["kind"])
            + (",test" if t.get("test") else "")
            + (",doctest" if t.get("doctest") else "")
            + ")"
            for t in p["targets"]
            if t["kind"] != ["bench"] or t.get("test") or t.get("doctest")
        )
        print(" ".join(bad))
') || return $?
    {
        echo "members $members"
        echo "gateway-targets $gateway"
        echo "smg-targets $smg_tests"
        echo "smg-benches $smg_benches"
        echo "bench-only-non-benches $bench_only_non_benches"
        for shard in $(shard_table | awk '{print $1}'); do
            echo "packages $shard $(packages_of "$shard")"
            commands_of "$shard" | sed "s/^/command $shard /"
        done
    } | python3 -c '
import sys
from collections import Counter
members = set(); gateway = []; smg_targets = []; smg_benches = []; bench_only_non_benches = []; packages = {}; commands = {}
for line in sys.stdin:
    kind, rest = line.rstrip("\n").split(" ", 1)
    if kind == "members": members = set(rest.split())
    elif kind == "gateway-targets": gateway = rest.split()
    elif kind == "smg-targets": smg_targets = rest.split()
    elif kind == "smg-benches": smg_benches = rest.split()
    elif kind == "bench-only-non-benches": bench_only_non_benches = rest.split()
    elif kind == "packages":
        shard, _, pkgs = rest.partition(" "); packages[shard] = pkgs.split()
    elif kind == "command":
        shard, _, cmd = rest.partition(" "); commands.setdefault(shard, []).append(cmd)
problems = []
if smg_targets:
    problems.append(f"smg has integration test targets {sorted(smg_targets)}; move them to smg-gateway-tests")
if smg_benches:
    problems.append(f"smg has bench targets {sorted(smg_benches)}; move them to smg-gateway-benches")
if bench_only_non_benches:
    problems.append(f"smg-gateway-benches has non-bench targets {sorted(bench_only_non_benches)}; keep it bench-only or assign a test shard")
# Two packages are split across paired shards:
# - `smg`: unit tests in gateway-unit (no rlib), doctests in gateway-integration (reuses rlib).
# - `smg-grand-central`: full feature suite in grand-central, isolated feature-subset builds in grand-central-subsets.
# `smg-gateway-benches` holds only [[bench]] targets (linted by rust-lint all-features), so no test shard runs it.
split = {
    "smg": {"gateway-unit", "gateway-integration"},
    "smg-grand-central": {"grand-central", "grand-central-subsets"},
}
owners = {}
for shard, pkgs in packages.items():
    for p in pkgs: owners.setdefault(p, set()).add(shard)
for p in sorted(members):
    got = owners.get(p, set())
    if p in split:
        want = split[p]
        if got != want: problems.append(f"{p}: tested by {sorted(got)}, expected {sorted(want)}")
    elif p == "smg-gateway-benches":
        if got: problems.append(f"{p}: bench-only package should not be in test shards {sorted(got)}")
    elif len(got) != 1: problems.append(f"{p}: tested by {sorted(got)}, expected exactly one shard")
for p in owners:
    if p not in members: problems.append(f"{p}: in a shard but not a workspace package")
# Every -p in the commands of a shard is in its package list and the other way round.
import re
for shard, cmds in commands.items():
    used = {m for c in cmds for m in re.findall(r"-p (\S+)", c)}
    if used != set(packages[shard]): problems.append(f"{shard}: commands test {sorted(used)} but the shard lists {sorted(packages[shard])}")
# The gateway integration shard runs every integration test binary once.
dealt = Counter(t for c in commands.get("gateway-integration", []) for t in re.findall(r"--test (\S+)", c))
if dealt != Counter(gateway): problems.append(f"gateway test binaries dealt {sorted(dealt.elements())} != {sorted(gateway)}")
if any(n != 1 for n in dealt.values()): problems.append("a gateway test binary is dealt twice")
for p in problems: print("ci_rust_tests.sh check:", p)
print(f"ci_rust_tests.sh check: {len(members)} packages, {len(gateway)} gateway integration test binaries: " + ("OK" if not problems else "FAILED"))
sys.exit(1 if problems else 0)
' || status=$?
    return $status
}

mode=${1:-}
case "$mode" in
    list)     shard_table ;;
    matrix)   matrix "${2:-[]}" "${3:-false}" ;;
    packages) shard_row "$2" >/dev/null; packages_of "$2" ;;
    commands) shard_row "$2" >/dev/null; [ "$2" != gateway-integration ] || load_metadata; commands_of "$2" ;;
    build|run) [ "$2" != gateway-integration ] || load_metadata; run_commands "$2" "$mode" ;;
    lint)     lint "${2:-}" ;;
    check)    load_metadata; check ;;
    *)
        sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
        exit 2 ;;
esac
