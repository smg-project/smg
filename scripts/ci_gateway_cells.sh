#!/usr/bin/env bash
# The gateway-cells job of pr-test-rust.yml: runs the behaviour cells and writes the job summary.
#
#   ci_gateway_cells.sh run <harness> <run folder> <advisory: true|false>
#   ci_gateway_cells.sh summary <outcome of the run step> <run folder>
#
# run: the harness's output goes to the log <run folder>.txt, the harness's and the log's exit
# statuses to <run folder>.status, and the harness's to $GITHUB_OUTPUT (a failed write there is
# noted in the status file). It exits 0 when every cell passed, and when a cell failed (harness
# exit 1) on an advisory run: outside a pull request the release check reads this job. Every
# other harness status fails it, as does a log, a status file or an output that cannot be written.
#
# summary: says in $GITHUB_STEP_SUMMARY which cells failed, or why none ran, and warns when a
# cell failed. It reads what the run step left and does not fail on a file the step did not leave.
# scripts/tests/test_ci_gateway_cells.py holds both to every event and outcome of the job.
set -uo pipefail

run() {
    local harness=$1 out=$2 advisory=$3
    "$harness" run --out "$out" 2>&1 | tee "$out.txt"
    local statuses=("${PIPESTATUS[@]}")
    set -e
    printf 'harness=%s\nlog=%s\n' "${statuses[0]}" "${statuses[1]}" > "$out.status"
    if ! echo "harness=${statuses[0]}" >> "$GITHUB_OUTPUT"; then
        echo 'output=failed' >> "$out.status"
        exit 1
    fi
    if [ "${statuses[1]}" != 0 ]; then
        echo "the log $out.txt could not be written" >&2
        exit 1
    fi
    if [ "${statuses[0]}" = 1 ] && [ "$advisory" = true ]; then
        exit 0
    fi
    exit "${statuses[0]}"
}

summary() {
    local outcome=$1 out=$2 harness="" log="" output="" line
    if [ -f "$out.status" ]; then
        while IFS= read -r line; do
            case "$line" in
                harness=*) harness=${line#harness=} ;;
                log=*) log=${line#log=} ;;
                output=*) output=${line#output=} ;;
            esac
        done < "$out.status"
    fi
    {
        echo '### Behaviour cells'
        echo '```text'
        if [ "$outcome" = skipped ]; then
            echo 'No cell ran: a step before the cells failed or ran out of time.'
        elif [ -z "$harness" ]; then
            echo 'The run step ended before it wrote its statuses: it ran out of time,'
            echo 'or the write failed.'
            tail -n 20 "$out.txt" 2>/dev/null || true
        elif [ "$output" = failed ]; then
            echo "The harness exited $harness, and the step could not write its output."
            grep -E '^(FAIL |     - |[0-9]+ cells?: )' "$out.txt" 2>/dev/null || true
        elif [ "$log" != 0 ]; then
            echo "The harness exited $harness, and its log could not be written."
        elif [ "$harness" = 1 ]; then
            grep -E '^(FAIL |     - |[0-9]+ cells?: )' "$out.txt" || true
        else
            echo "The run could not be made: the harness exited $harness."
            tail -n 20 "$out.txt" 2>/dev/null || true
        fi
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
    if [ "$harness" = 1 ] && [ "$log" = 0 ] && [ -z "$output" ]; then
        echo "::warning::A behaviour cell failed; the job summary names it."
    fi
}

case "${1:-}" in
    run) shift; run "$@" ;;
    summary) shift; summary "$@" ;;
    *)
        echo "usage: ci_gateway_cells.sh run <harness> <run folder> <advisory>" >&2
        echo "       ci_gateway_cells.sh summary <outcome> <run folder>" >&2
        exit 2 ;;
esac
