#!/usr/bin/env bash
# No-GPU routing-policy A/B harness for SMG, using the realistic mock engine.
#
# For each routing policy, this launches an IGW gateway plus a fleet of mock
# workers running the continuous-batching engine simulator (crates/mock_worker
# --engine realistic), drives the same Poisson workload (scripts/sim_load.py),
# and prints a side-by-side table of TTFT / ITL / E2E / throughput. Because the
# mock reports realistic loads and emits KV-cache events, least_load and
# cache_aware engage exactly as they would against a real engine — on CPU.
#
# Modes:
#   grpc (default) — full fidelity. The gateway tokenizes prompts and routes on
#     token ids, so BOTH least_load (queued token-work) and cache_aware
#     (event-driven KV overlap) are exercised. Requires a real tokenizer for the
#     model (default: the public `gpt2`, downloaded by the gateway, or pass a
#     local dir via --tokenizer). Workers register with runtime=tokenspeed.
#   http — offline-friendly. No tokenizer needed; drives least_load + latency and
#     the approximate (string-tree) cache_aware. Workers register runtime=sglang.
#
# Usage:
#   scripts/sim_ab.sh [--mode grpc|http] [--workers N] [--rps R] [--duration S]
#                     [--policies "p1 p2 ..."] [--tokenizer ID|DIR]
#                     [--output-tokens N] [--gw-port P] [--metrics-port P]
#                     [--http-base-port P] [--grpc-base-port P]
#                     [--max-error-share F] [--no-build]
# Examples:
#   scripts/sim_ab.sh --mode grpc --workers 8 --rps 120 --duration 30
#   scripts/sim_ab.sh --mode http --workers 16 --policies "random least_load"
set -euo pipefail

# ---- defaults ----
MODE=grpc
WORKERS=8
POLICIES="random round_robin least_load cache_aware"
RPS=80
DURATION=20
OUTPUT_TOKENS=64
TOKENIZER=gpt2
SHARED_PREFIX_WORDS=200
SHARED_PREFIX_FRAC=0.7
GW_PORT=30100
METRICS_PORT=29000
HTTP_BASE=9200
GRPC_BASE=19200
MODEL=mock-model
# The largest share of a policy's requests that may fail, from 0 to 1.
MAX_ERROR_SHARE=0.01
BUILD=1
# Realistic engine knobs (forwarded to mock-worker).
PREFILL_TPS=8000
DECODE_BASE_MS=6
DECODE_PER_REQ_MS=0.35
MAX_RUNNING=256
KV_TOKENS=524288
BLOCK_SIZE=16
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Set variable $1 to the value $3 of flag $2, read as a whole number in base ten.
set_number() {
  if [[ ! "$3" =~ ^[0-9]+$ ]]; then
    echo "$2 takes a whole number, not '$3'" >&2
    exit 2
  fi
  printf -v "$1" '%d' "$((10#$3))"
  # Bash arithmetic wraps above 2^63-1; a value that wrapped no longer reads as $3.
  local digits="${3#"${3%%[!0]*}"}"
  if [[ "${!1}" != "${digits:-0}" ]]; then
    echo "$2 is too large: '$3'" >&2
    exit 2
  fi
}

# Exit unless every range "flag first count" given lies within 1-65535 and
# shares no port with another; a shared port would leave one process unbound.
refuse_bad_port_ranges() {
  local flags=() firsts=() counts=() i j
  while (($# > 0)); do
    flags+=("$1"); firsts+=("$2"); counts+=("$3"); shift 3
  done
  for i in "${!flags[@]}"; do
    if ((firsts[i] < 1 || firsts[i] > 65535 || counts[i] > 65536 - firsts[i])); then
      echo "${flags[i]} ${firsts[i]} with ${counts[i]} port(s) is not within 1-65535" >&2; exit 2
    fi
    for ((j = 0; j < i; j++)); do
      if ((firsts[i] < firsts[j] + counts[j] && firsts[j] < firsts[i] + counts[i])); then
        echo "${flags[i]} and ${flags[j]} share a port; move one of them" >&2; exit 2
      fi
    done
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --workers) set_number WORKERS "$1" "$2"; shift 2 ;;
    --policies) POLICIES="$2"; shift 2 ;;
    --rps) RPS="$2"; shift 2 ;;
    --duration) set_number DURATION "$1" "$2"; shift 2 ;;
    --output-tokens) set_number OUTPUT_TOKENS "$1" "$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --shared-prefix-frac) SHARED_PREFIX_FRAC="$2"; shift 2 ;;
    --kv-tokens) set_number KV_TOKENS "$1" "$2"; shift 2 ;;
    --max-running) set_number MAX_RUNNING "$1" "$2"; shift 2 ;;
    --decode-per-req-ms) DECODE_PER_REQ_MS="$2"; shift 2 ;;
    --gw-port) set_number GW_PORT "$1" "$2"; shift 2 ;;
    --metrics-port) set_number METRICS_PORT "$1" "$2"; shift 2 ;;
    --http-base-port) set_number HTTP_BASE "$1" "$2"; shift 2 ;;
    --grpc-base-port) set_number GRPC_BASE "$1" "$2"; shift 2 ;;
    --max-error-share) MAX_ERROR_SHARE="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  grpc) MOCK_BASE=$GRPC_BASE; MOCK_BASE_FLAG=--grpc-base-port ;;
  http) MOCK_BASE=$HTTP_BASE; MOCK_BASE_FLAG=--http-base-port ;;
  *) echo "--mode must be grpc|http" >&2; exit 2 ;;
esac
if ((WORKERS < 1 || DURATION < 1)); then
  echo "--workers and --duration must be at least 1" >&2; exit 2
fi
if [[ ! "$MAX_ERROR_SHARE" =~ ^(0|0?\.[0-9]+|0\.|1|1\.0*)$ ]]; then
  echo "--max-error-share takes a number between 0 and 1, not '$MAX_ERROR_SHARE'" >&2; exit 2
fi
refuse_bad_port_ranges --gw-port "$GW_PORT" 1 --metrics-port "$METRICS_PORT" 1 \
  "$MOCK_BASE_FLAG" "$MOCK_BASE" "$WORKERS"

ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
if [[ "$BUILD" -eq 1 ]]; then
  echo "==> building smg + mock-worker (release)"
  RUSTC_WRAPPER="" cargo build --release -p smg -p mock-worker
fi
SMG="$CARGO_TARGET_DIR/release/smg"
MOCK="$CARGO_TARGET_DIR/release/mock-worker"
[[ -x "$SMG" && -x "$MOCK" ]] || { echo "binaries missing (drop --no-build)" >&2; exit 1; }

# True while $1 is a child this shell has not reaped. Once reaped, its id can
# go to another process, which a check by id alone (kill -0) cannot tell apart.
is_running() {
  local pid
  for pid in $(jobs -rp); do
    if [[ "$pid" == "$1" ]]; then return 0; fi
  done
  return 1
}

# Ask the given children to stop (TERM), wait up to 5 s, then KILL what is left.
stop_pids() {
  local pid live="" left=""
  for pid in "$@"; do
    if is_running "$pid"; then kill -TERM "$pid" 2>/dev/null || true; live="$live $pid"; fi
  done
  for _ in $(seq 1 25); do
    left=""
    for pid in $live; do
      if is_running "$pid"; then left="$left $pid"; fi
    done
    live="$left"
    if [[ -z "$live" ]]; then break; fi
    sleep 0.2
  done
  for pid in $live; do
    if is_running "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
  done
  return 0
}

# A listener already on one of these ports would answer in place of this run's.
# Only a refused connection counts as free; a connection not made in 1 s is busy.
# $1 is the flag that moves the ports, the rest are the ports.
refuse_busy_ports() {
  local flag="$1" busy
  shift
  busy=$(python3 -I -c '
import socket, sys
for port in sys.argv[1:]:
    try:
        socket.create_connection(("127.0.0.1", int(port)), timeout=1).close()
    except ConnectionRefusedError:
        continue
    except OSError:
        pass
    print(port)
    break
' "$@")
  if [[ -n "$busy" ]]; then
    echo "port $busy is in use (another run?); stop it, or pass another $flag" >&2
    exit 1
  fi
}

# Exit non-zero unless policy $1's load summary shows a request sent and at
# most $MAX_ERROR_SHARE of the requests sent did not succeed. The generator's
# exit status is not consulted: it is non-zero whenever nothing succeeded.
policy_passed() {
  python3 -I - "$1" "$RESULTS/$1.json" "$MAX_ERROR_SHARE" <<'PY'
import json, sys
from fractions import Fraction
policy, path, share = sys.argv[1:]
try:
    with open(path) as f:
        summary = json.load(f)
except (OSError, ValueError):
    sys.exit(f"{policy}: the load generator wrote no summary")
sent = summary["sent"]
failed = sent - summary["ok"]
if sent == 0 or failed > sent * Fraction(share):
    sys.exit(f"{policy}: {failed} of {sent} requests failed; --max-error-share is {share}")
PY
}

refuse_busy_run_ports() {
  refuse_busy_ports --gw-port "$GW_PORT"
  refuse_busy_ports --metrics-port "$METRICS_PORT"
  refuse_busy_ports "$MOCK_BASE_FLAG" $(seq "$MOCK_BASE" $((MOCK_BASE + WORKERS - 1)))
}

# Exit if a child this run started (the mock, the gateway) is no longer running.
require_children() {
  if [[ -n "$MOCK_PID" ]] && ! is_running "$MOCK_PID"; then
    echo "the mock workers exited; see $MOCK_LOG" >&2
    exit 1
  fi
  if [[ -n "$GW_PID" ]] && ! is_running "$GW_PID"; then
    echo "the gateway exited; see $GW_LOG" >&2
    exit 1
  fi
}

wait_for_gateway() {
  local ready="" deadline=$((SECONDS + 60))
  while ((SECONDS < deadline)); do
    if curl -sf --max-time 2 "http://127.0.0.1:$GW_PORT/health" >/dev/null 2>&1; then ready=1; fi
    require_children
    if [[ -n "$ready" ]]; then return 0; fi
    sleep 1
  done
  echo "the gateway did not answer /health in 60 s; see $GW_LOG" >&2
  exit 1
}

GW_PID=""; MOCK_PID=""; GW_LOG=""; MOCK_LOG=""; FAILED=""
cleanup() {
  # A second signal must not cut the teardown short.
  trap '' INT TERM HUP
  stop_pids "$MOCK_PID" "$GW_PID"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# Each run writes to its own folder, so a run never touches another's files.
refuse_busy_run_ports
LOGDIR=$(mktemp -d "${TMPDIR:-/tmp}/smg-sim.XXXXXX")
RESULTS="$LOGDIR/results"
mkdir "$RESULTS"
MOCK_LOG="$LOGDIR/mock.log"
echo "==> logs: $LOGDIR  results: $RESULTS  mode: $MODE  workers: $WORKERS"

start_fleet() {
  # Fresh fleet per policy → a clean prefix cache (no cross-policy carryover).
  local args=(--model "$MODEL" --engine realistic
    --prefill-tps "$PREFILL_TPS" --decode-base-ms "$DECODE_BASE_MS"
    --decode-per-req-ms "$DECODE_PER_REQ_MS" --max-running "$MAX_RUNNING"
    --kv-tokens "$KV_TOKENS" --block-size "$BLOCK_SIZE" --output-tokens "$OUTPUT_TOKENS")
  refuse_busy_run_ports
  if [[ "$MODE" == grpc ]]; then
    args+=(--grpc-base-port "$GRPC_BASE" --grpc-count "$WORKERS")
  else
    args+=(--http-base-port "$HTTP_BASE" --http-count "$WORKERS")
  fi
  "$MOCK" "${args[@]}" >"$MOCK_LOG" 2>&1 &
  MOCK_PID=$!
  sleep 2
  require_children
}

register_workers() {
  local W="http://127.0.0.1:$GW_PORT/workers"
  local H='"health":{"disable_health_check":true}'
  if [[ "$MODE" == grpc ]]; then
    # runtime=tokenspeed; per-worker tokenizer label so the gateway tokenizes
    # mock-model; kv_block_size seeds the cache-aware block size.
    seq "$GRPC_BASE" $((GRPC_BASE + WORKERS - 1)) | xargs -P 16 -I{} \
      curl -s -o /dev/null --max-time 20 -X POST "$W" -H 'content-type: application/json' \
      -d "{\"url\":\"grpc://127.0.0.1:{}\",\"connection_mode\":\"grpc\",\"runtime\":\"tokenspeed\",\"models\":[{\"id\":\"$MODEL\"}],\"labels\":{\"tokenizer_path\":\"$TOKENIZER\"},\"kv_block_size\":$BLOCK_SIZE,$H}" || true
  else
    seq "$HTTP_BASE" $((HTTP_BASE + WORKERS - 1)) | xargs -P 16 -I{} \
      curl -s -o /dev/null --max-time 20 -X POST "$W" -H 'content-type: application/json' \
      -d "{\"url\":\"http://127.0.0.1:{}\",\"connection_mode\":\"http\",\"runtime\":\"sglang\",\"models\":[{\"id\":\"$MODEL\"}],$H}" || true
  fi
}

run_policy() {
  local policy="$1"
  echo "==> policy: $policy"
  start_fleet

  local gw_args=(--host 127.0.0.1 --port "$GW_PORT" --prometheus-port "$METRICS_PORT"
    --prometheus-host 127.0.0.1 --enable-igw --policy "$policy")
  # NOTE: tokenizer autoload stays ENABLED in grpc mode — the sim needs real
  # tokenization for token-aware routing. (scale_test.sh disables it because it
  # only measures registration/routing cost, not generation.)
  GW_LOG="$LOGDIR/gateway-$policy.log"
  "$SMG" "${gw_args[@]}" >"$GW_LOG" 2>&1 &
  GW_PID=$!

  wait_for_gateway
  register_workers

  # Give workers time to reach Ready (and, in grpc mode, the tokenizer to load).
  sleep 5
  # Use /v1/completions (raw prompt, no chat template) so any tokenizer works —
  # base tokenizers like gpt2 have no chat_template. (For chat, start the gateway
  # with --chat-template and switch sim_load.py to --endpoint chat.)
  local warm
  warm=$(curl -s --max-time 30 "http://127.0.0.1:$GW_PORT/v1/completions" \
    -H 'content-type: application/json' \
    -d "{\"model\":\"$MODEL\",\"prompt\":\"warmup\",\"max_tokens\":4}" || true)
  if ! grep -q '"choices"' <<<"$warm"; then
    echo "    WARN: warmup failed for $policy (tokenizer not ready in grpc mode?)" >&2
    echo "    response: ${warm:0:200}" >&2
  fi

  rm -f "$RESULTS/$policy.json"
  python3 "$ROOT/scripts/sim_load.py" \
    --url "http://127.0.0.1:$GW_PORT/v1/completions" --endpoint completions --model "$MODEL" \
    --rps "$RPS" --duration "$DURATION" --output-tokens "$OUTPUT_TOKENS" \
    --shared-prefix-words "$SHARED_PREFIX_WORDS" --shared-prefix-frac "$SHARED_PREFIX_FRAC" \
    --label "$policy" --json "$RESULTS/$policy.json" || true
  policy_passed "$policy" || FAILED="$FAILED $policy"
  require_children

  stop_pids "$MOCK_PID" "$GW_PID"; GW_PID=""; MOCK_PID=""
  sleep 2
}

for p in $POLICIES; do
  run_policy "$p"
done

echo
echo "================ A/B comparison (mode=$MODE, workers=$WORKERS, rps=$RPS, ${DURATION}s) ================"
python3 - "$RESULTS" <<'PY'
import glob, json, os, sys
results_dir = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
    with open(path) as f:
        rows.append(json.load(f))
if not rows:
    print("no results"); sys.exit(1)
hdr = ["policy", "ok", "err", "rps", "out_tps",
       "TTFT_p50", "TTFT_p90", "TTFT_p99", "ITL_p50", "E2E_p50", "E2E_p99"]
print("{:<14}{:>7}{:>6}{:>7}{:>9}{:>10}{:>10}{:>10}{:>9}{:>10}{:>10}".format(*hdr))
for r in rows:
    print("{:<14}{:>7}{:>6}{:>7}{:>9}{:>10}{:>10}{:>10}{:>9}{:>10}{:>10}".format(
        r.get("label", "?"), r["ok"], r["sent"] - r["ok"], r["achieved_rps"], r["output_tps"],
        r["ttft_ms_p50"], r["ttft_ms_p90"], r["ttft_ms_p99"],
        r["itl_ms_p50"], r["e2e_ms_p50"], r["e2e_ms_p99"]))
print("\n(ms unless noted; lower TTFT/ITL/E2E is better; cache_aware should win")
print(" TTFT on shared-prefix workloads, least_load should tighten the tail.)")
PY
if [[ -n "$FAILED" ]]; then
  echo "policies that failed:$FAILED" >&2
  exit 1
fi
echo "==> done"
