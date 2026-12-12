#!/usr/bin/env bash
# Scale-test rig for the SMG gateway using mock workers (crates/mock_worker).
#
# Launches one IGW gateway, starts N mock HTTP and/or gRPC workers in a single
# mock-worker process, REST-registers them, then samples the GATEWAY process's
# CPU and /health latency at idle and (optionally) under load. Per-PID sampling
# isolates the gateway so the mock's own CPU does not confound the measurement.
#
# Usage:
#   scripts/scale_test.sh [--http N] [--grpc N] [--policy P] [--rps R]
#                         [--duration S] [--gen-ms MS] [--gw-port P]
#                         [--metrics-port P] [--http-base-port P]
#                         [--grpc-base-port P] [--no-build]
#
# Examples:
#   scripts/scale_test.sh --http 2000 --policy cache_aware --rps 500 --duration 30
#   scripts/scale_test.sh --grpc 1000 --policy least_load
set -euo pipefail

# ---- defaults ----
HTTP=0
GRPC=0
POLICY="cache_aware"
RPS=0
DURATION=20
GEN_MS=5
GW_PORT=30000
METRICS_PORT=29000
HTTP_BASE=9000
GRPC_BASE=19000
MODEL="mock-model"
BUILD=1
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
    --http) set_number HTTP "$1" "$2"; shift 2 ;;
    --grpc) set_number GRPC "$1" "$2"; shift 2 ;;
    --policy) POLICY="$2"; shift 2 ;;
    --rps) set_number RPS "$1" "$2"; shift 2 ;;
    --duration) set_number DURATION "$1" "$2"; shift 2 ;;
    --gen-ms) set_number GEN_MS "$1" "$2"; shift 2 ;;
    --gw-port) set_number GW_PORT "$1" "$2"; shift 2 ;;
    --metrics-port) set_number METRICS_PORT "$1" "$2"; shift 2 ;;
    --http-base-port) set_number HTTP_BASE "$1" "$2"; shift 2 ;;
    --grpc-base-port) set_number GRPC_BASE "$1" "$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$HTTP" -eq 0 && "$GRPC" -eq 0 ]]; then
  echo "pass --http N and/or --grpc N" >&2; exit 2
fi
PORT_RANGES=(--gw-port "$GW_PORT" 1 --metrics-port "$METRICS_PORT" 1)
if ((HTTP > 0)); then PORT_RANGES+=(--http-base-port "$HTTP_BASE" "$HTTP"); fi
if ((GRPC > 0)); then PORT_RANGES+=(--grpc-base-port "$GRPC_BASE" "$GRPC"); fi
refuse_bad_port_ranges "${PORT_RANGES[@]}"
if ((RPS > 0 && DURATION < 1)); then
  echo "--duration must be at least 1 with --rps" >&2; exit 2
fi

# Thousands of mock ports + gateway connections need plenty of file descriptors.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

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

GW_PID=""; MOCK_PID=""; LOAD_PID=""; GW_LOG=""; MOCK_LOG=""
cleanup() {
  # A second signal must not cut the teardown short.
  trap '' INT TERM HUP
  stop_pids "$LOAD_PID" "$MOCK_PID" "$GW_PID"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# Pin the target dir so `cargo build` and binary resolution always agree. The
# environment may otherwise redirect the target dir to a hash that is not stable
# across invocations (causing cold rebuilds + wrong paths). Override by exporting
# CARGO_TARGET_DIR before running this script (e.g. point it at a warm dir).
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
if [[ "$BUILD" -eq 1 ]]; then
  echo "==> building smg + mock-worker (release, sccache off) into $CARGO_TARGET_DIR"
  RUSTC_WRAPPER="" cargo build --release -p smg -p mock-worker
fi
SMG="$CARGO_TARGET_DIR/release/smg"
MOCK="$CARGO_TARGET_DIR/release/mock-worker"
if [[ ! -x "$SMG" || ! -x "$MOCK" ]]; then
  echo "binaries not found in $CARGO_TARGET_DIR/release (run without --no-build)" >&2
  exit 1
fi
echo "    smg=$SMG"

# Redirect both processes to log files. If they inherited this script's stdout
# (often an unread pipe), their heavy logging would fill the pipe buffer and
# block the process — stalling the gateway before it serves.
refuse_busy_ports --gw-port "$GW_PORT"
refuse_busy_ports --metrics-port "$METRICS_PORT"
[[ "$HTTP" -gt 0 ]] && refuse_busy_ports --http-base-port $(seq "$HTTP_BASE" $((HTTP_BASE + HTTP - 1)))
[[ "$GRPC" -gt 0 ]] && refuse_busy_ports --grpc-base-port $(seq "$GRPC_BASE" $((GRPC_BASE + GRPC - 1)))
LOGDIR=$(mktemp -d "${TMPDIR:-/tmp}/smg-scale.XXXXXX")
MOCK_LOG="$LOGDIR/mock.log"; GW_LOG="$LOGDIR/gateway.log"
echo "==> logs: $LOGDIR/{mock,gateway}.log"

# ---- start mock workers (one process, many ports) ----
echo "==> starting mock workers: $HTTP http, $GRPC grpc"
MOCK_ARGS=(--model "$MODEL" --gen-ms "$GEN_MS")
[[ "$HTTP" -gt 0 ]] && MOCK_ARGS+=(--http-base-port "$HTTP_BASE" --http-count "$HTTP")
[[ "$GRPC" -gt 0 ]] && MOCK_ARGS+=(--grpc-base-port "$GRPC_BASE" --grpc-count "$GRPC")
"$MOCK" "${MOCK_ARGS[@]}" >"$MOCK_LOG" 2>&1 &
MOCK_PID=$!
sleep 2
require_children

# ---- start gateway in IGW mode ----
echo "==> starting gateway on :$GW_PORT (policy=$POLICY, IGW)"
GW_ARGS=(--host 127.0.0.1 --port "$GW_PORT" --prometheus-port "$METRICS_PORT"
  --prometheus-host 127.0.0.1 --enable-igw --policy "$POLICY")
# gRPC workers need a tokenizer; skip autoload so registration/routing can be
# measured without a real tokenizer (generation itself is not exercised here).
[[ "$GRPC" -gt 0 ]] && GW_ARGS+=(--disable-tokenizer-autoload)
"$SMG" "${GW_ARGS[@]}" >"$GW_LOG" 2>&1 &
GW_PID=$!

echo "==> waiting for gateway /health"
wait_for_gateway

# ---- register workers via REST, in parallel ----
# Health disabled so workers are instantly Ready/routable — isolates routing
# cost from the per-worker health-probe loop (and avoids the 60s promote wait).
# Direct curl per port ({} = port via xargs); model/mode pinned so routing has a
# concrete model (bare-URL auto-detect leaves model_id "unknown" -> 404 on route).
echo "==> registering workers via POST /workers"
H='"health":{"disable_health_check":true}'
W="http://127.0.0.1:$GW_PORT/workers"
if [[ "$HTTP" -gt 0 ]]; then
  seq "$HTTP_BASE" $((HTTP_BASE + HTTP - 1)) | xargs -P 32 -I{} \
    curl -s -o /dev/null --max-time 15 -X POST "$W" -H 'content-type: application/json' \
    -d "{\"url\":\"http://127.0.0.1:{}\",\"connection_mode\":\"http\",\"runtime\":\"sglang\",\"models\":[{\"id\":\"$MODEL\"}],$H}" || true
fi
if [[ "$GRPC" -gt 0 ]]; then
  seq "$GRPC_BASE" $((GRPC_BASE + GRPC - 1)) | xargs -P 32 -I{} \
    curl -s -o /dev/null --max-time 15 -X POST "$W" -H 'content-type: application/json' \
    -d "{\"url\":\"grpc://127.0.0.1:{}\",\"connection_mode\":\"grpc\",\"runtime\":\"tokenspeed\",\"models\":[{\"id\":\"$MODEL\"}],$H}" || true
fi

echo "==> waiting for workers to become Ready"
EXPECT=$((HTTP + GRPC))
# Accept ~95%: a few ports may collide and a couple of workflows lag.
NEED=$((EXPECT * 95 / 100))
if [[ "$NEED" -lt 1 ]]; then NEED=1; fi
n=0
deadline=$((SECONDS + 120))
while ((SECONDS < deadline)); do
  body=$(curl -sf --max-time 20 "http://127.0.0.1:$GW_PORT/workers" 2>/dev/null || true)
  n=$(printf '%s' "$body" | grep -o '"url"' | wc -l | tr -d ' ' || true)
  n=${n:-0}
  [[ "$n" -ge "$NEED" ]] && break
  sleep 1
done
if [[ "${n:-0}" -lt "$NEED" ]]; then
  echo "only ${n:-0} of $EXPECT workers registered in 120 s (need $NEED); see $GW_LOG" >&2
  exit 1
fi
echo "    registered $n / $EXPECT workers"

# ---- sample gateway CPU + /health latency ----
# About once a second until $2 seconds from now; a probe gets at most 10 s and the time left.
sample() {
  local label="$1" end=$((SECONDS + $2)) left
  echo "==> [$label] sampling gateway PID $GW_PID for ${2}s"
  while left=$((end - SECONDS)); ((left > 0)); do
    require_children
    cpu=$(ps -p "$GW_PID" -o pcpu= 2>/dev/null | tr -d ' ' || true)
    rss=$(ps -p "$GW_PID" -o rss= 2>/dev/null | tr -d ' ' || true)
    hl=$(curl -so /dev/null --max-time $((left < 10 ? left : 10)) -w '%{time_total}' "http://127.0.0.1:$GW_PORT/health" 2>/dev/null) || hl="${hl}(failed)"
    echo "    [$label] cpu=${cpu:-NA}% rss_kb=${rss:-NA} health_s=${hl}"
    sleep 1
  done
}

sample "idle" 5

# ---- optional load phase ----
if [[ "$RPS" -gt 0 ]]; then
  echo "==> load: ${RPS} rps for ${DURATION}s against /v1/chat/completions"
  LOAD_ARGS=(--url "http://127.0.0.1:$GW_PORT/v1/chat/completions"
    --model "$MODEL" --rps "$RPS" --duration "$DURATION")
  # Without a tokenizer, a gRPC-only fleet has no request that can succeed.
  ((GRPC > 0 && HTTP == 0)) && LOAD_ARGS+=(--failures-expected)
  python3 "$ROOT/scripts/scale_load.py" "${LOAD_ARGS[@]}" &
  LOAD_PID=$!
  sample "load" "$DURATION"
  if ! wait "$LOAD_PID"; then
    echo "the load generator failed" >&2
    exit 1
  fi
fi
# The children may have exited during the last probe or the load generator's drain.
require_children

echo "==> done (gateway pid $GW_PID, mock pid $MOCK_PID); tearing down"
