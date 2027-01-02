#!/usr/bin/env bash
# Runs the fuzz targets for a bounded time each, spec_bytes seeded from the crate's spec fixtures
# (../tests/specs), and prints one row per target: executions, executions per second, coverage
# edges, corpus units and crashes. Exits 1 when any target found a crash, never ran, or ended with
# an error and no artifact; a crash's artifact is under artifacts/<label>/<target>/ and the log
# under logs/<label>/<target>.log.
#
#   run.sh [--minutes N] [--jobs J] [--sanitizer none|address] [--max-len BYTES] [--label NAME]
#          [--summary-only] [target ...]
#
# Defaults: every target, 10 minutes each, one at a time, no sanitizer (the crate forbids unsafe
# code), inputs up to 8 KiB, label run. A target stops at its first crash. The summary counts a
# target's artifacts by the `breach <name>` the harness names when it replays them. A spec_shaped
# artifact means a document only beside the bases of the commit that found it, so its document is
# written to documents/<label>/spec_shaped/<artifact>.yaml, which replays through spec_bytes at any
# later commit; a document already there is kept as it is. --label NAME keeps a run's logs,
# artifacts and documents under logs/NAME, artifacts/NAME and documents/NAME, apart from other
# runs'; --summary-only prints the table of a run already made.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
minutes=10
jobs=1
sanitizer=none
max_len=8192
label=run
summary_only=
targets=()
while [ $# -gt 0 ]; do
  case $1 in
    --minutes) minutes=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --sanitizer) sanitizer=$2; shift 2 ;;
    --max-len) max_len=$2; shift 2 ;;
    --label) label=$2; shift 2 ;;
    --summary-only) summary_only=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    -*) echo "run.sh: unknown option $1" >&2; exit 2 ;;
    *) targets+=("$1"); shift ;;
  esac
done
# A target named twice would run twice under one label, and its second run would take the place
# of the first's log and exit code.
repeated=$(printf '%s\n' "${targets[@]}" | sort | uniq -d)
if [ -n "$repeated" ]; then echo "run.sh: a target named twice: $repeated" >&2; exit 2; fi
# A run is bounded: libFuzzer reads a total time of zero as no bound at all, and so one too long
# for the 32 bits it keeps the seconds in.
for number in "$minutes" "$jobs" "$max_len"; do
  case $number in
    ''|*[!0-9]*|0*|???????*) echo "run.sh: not a number from 1 to 999999: $number" >&2; exit 2 ;;
  esac
done

cd "$here"
# Listed in an assignment, so that a `cargo fuzz` that cannot list stops the script here.
listed=$(cargo +nightly fuzz list)
if [ ${#targets[@]} -eq 0 ]; then
  mapfile -t targets <<< "$listed"
fi
# A target dir of its own when the caller names one, so that the instrumented build never mixes
# with the workspace's artifacts.
target_dir=()
build_dir=$here/target
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  build_dir=$CARGO_TARGET_DIR/grand-central-fuzz
  target_dir=(--target-dir "$build_dir")
fi
triple=$(rustc +nightly -vV | sed -n 's/^host: //p')
logs=logs/$label
artifacts=artifacts/$label
documents=documents/$label
mkdir -p "$logs" "$artifacts" corpus

if [ -z "$summary_only" ]; then
  for target in "${targets[@]}"; do
    cargo +nightly fuzz build --sanitizer "$sanitizer" "${target_dir[@]}" "$target"
  done
fi

run_one() {
  local target=$1
  # An earlier run's log and exit code go first: a run that stops before its target starts then
  # reads as one that never ran, not as the earlier run.
  rm -f "$logs/$target.log" "$logs/$target.exit"
  mkdir -p "corpus/$target" "$artifacts/$target"
  # The spec fixtures seed spec_bytes, each named by its folder too. spec_shaped reads structured
  # bytes, and empty bytes already give it a whole document, so it starts with no seed.
  if [ "$target" = spec_bytes ]; then
    for seed in ../tests/specs/*.yaml; do
      dest="corpus/$target/$(basename "$(dirname "$seed")")-$(basename "$seed")"
      [ -e "$dest" ] || cp "$seed" "$dest"
    done
  fi
  # A run that ends with an error leaves its exit code beside its log: with a crash there is an
  # artifact too, and without one (a target the host killed, an artifact that could not be
  # written) the code is all that says so.
  cargo +nightly fuzz run --sanitizer "$sanitizer" "${target_dir[@]}" "$target" "corpus/$target" -- \
    -max_total_time=$((minutes * 60)) -max_len="$max_len" -timeout=10 -print_final_stats=1 \
    -artifact_prefix="$artifacts/$target/" > "$logs/$target.log" 2>&1 || echo $? > "$logs/$target.exit"
}

# The breach each artifact of `target` names when the target's binary replays it, counted; at
# most two hundred artifacts are replayed, each under the run's own bound on one input.
classes_of() {
  local target=$1 binary="$build_dir/$triple/release/$1" class
  local -a found
  mapfile -t found < <(find "$artifacts/$target" -type f | sort)
  for artifact in "${found[@]:0:200}"; do
    class=$("$binary" -timeout=10 "$artifact" 2>&1 | grep -oE 'breach [a-z-]+' | head -1 | cut -d' ' -f2 || true)
    echo "${class:-other}"
  done | sort | uniq -c | sort -rn | awk '{printf "%s%s (%d)", (NR>1?", ":""), $2, $1}'
}

# The document a spec_shaped artifact means, as `cargo fuzz fmt` prints it, written to `document`.
# fmt prints the build's output and a preamble before the document, all on stderr; the document is
# what follows the preamble's blank line, without the one line fmt ends it with. A blank line of
# the document's own stays: at the end of a block scalar it is part of a value.
document_of() {
  local artifact=$1 document=$2
  cargo +nightly fuzz fmt --sanitizer "$sanitizer" "${target_dir[@]}" spec_shaped "$artifact" 2>&1 |
    awk 'kept { if (held) print line; line = $0; held = 1; next }
         $0 == "Output of `std::fmt::Debug`:" { kept = 1; getline }' > "$document"
  [ -s "$document" ]
}

stopped=0
if [ -z "$summary_only" ]; then
  # What this run finds is newer than this file.
  touch "$logs/started"
  # The runs are waited for by pid; a run that ended leaves the list, so a later `wait -n` never
  # names a job already reaped. A target that failed says so in the summary, by its exit code. A
  # run that stopped before its target started has none: its own status is kept, and fails the
  # script after the summary.
  runs=()
  running=0
  for target in "${targets[@]}"; do
    run_one "$target" &
    runs+=($!)
    running=$((running + 1))
    if [ "$running" -ge "$jobs" ]; then
      wait -n -p finished "${runs[@]}" || stopped=1
      left=()
      for pid in "${runs[@]}"; do [ "$pid" = "${finished:-}" ] || left+=("$pid"); done
      runs=("${left[@]}")
      running=$((running - 1))
    fi
  done
  for pid in "${runs[@]}"; do wait "$pid" || stopped=1; done
  # A spec_shaped artifact's bytes mean a document only beside the bases they were made with, so
  # its document is kept as YAML, outside artifacts/, where every file counts as a crash. A
  # document fmt does not give leaves the crash, and the exit code, as they are. Only this
  # run's artifacts are read: an earlier one was found beside other bases, and a document
  # already there was written beside its own, and stays.
  if [ -d "$artifacts/spec_shaped" ]; then
    mapfile -t shaped < <(find "$artifacts/spec_shaped" -type f -newer "$logs/started" | sort)
    for artifact in "${shaped[@]}"; do
      mkdir -p "$documents/spec_shaped"
      document="$documents/spec_shaped/$(basename "$artifact").yaml"
      [ ! -e "$document" ] || continue
      if ! document_of "$artifact" "$document"; then
        echo "run.sh: cargo fuzz fmt gave no document for $artifact" >&2
        rm -f "$document"
      fi
    done
  fi
fi

failed=$stopped
echo
echo "run $label: $minutes min per target, sanitizer $sanitizer, max_len $max_len"
echo
echo "| target | minutes | executions | exec/s | edges | corpus units | crashes | classes |"
echo "|---|---|---|---|---|---|---|---|"
for target in "${targets[@]}"; do
  log="$logs/$target.log"
  # The last status line carries the executions (`#N`), the rate (`exec/s`, over the time the
  # target ran: less than its budget when it stopped at a crash) and the edges (`cov:`). No
  # execution count and no crash means the target never ran (a flag libFuzzer refused, a missing
  # binary): that fails the run as a crash does, and so does an exit code with no artifact. A
  # crash while the corpus loads comes before the first status line, so the crashes are read
  # first.
  executions=$(grep -oE '^#[0-9]+' "$log" 2>/dev/null | tail -1 | tr -d '#' || true)
  per_second=$(grep -oE 'exec/s:? *[0-9]+' "$log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$' || true)
  edges=$(grep -o 'cov: [0-9]*' "$log" 2>/dev/null | tail -1 | awk '{print $2}' || true)
  # A target the label never ran has no directories yet: zero units, zero crashes, and the
  # table goes on (set -e would otherwise stop at the first missing one under --summary-only).
  units=0
  if [ -d "corpus/$target" ]; then units=$(find "corpus/$target" -type f | wc -l | tr -d ' '); fi
  crashes=0
  if [ -d "$artifacts/$target" ]; then crashes=$(find "$artifacts/$target" -type f | wc -l | tr -d ' '); fi
  classes=none
  if [ "$crashes" -gt 0 ]; then
    failed=1
    classes=$(classes_of "$target")
  elif [ -z "$executions" ]; then
    failed=1
    classes="never ran"
  elif [ -e "$logs/$target.exit" ]; then
    failed=1
    classes="exit $(cat "$logs/$target.exit"), no artifact"
  fi
  echo "| $target | $minutes | ${executions:-?} | ${per_second:-?} | ${edges:-?} | $units | $crashes | $classes |"
done
if [ "$stopped" -ne 0 ]; then echo "run.sh: a run stopped before its target started" >&2; fi
exit $failed
