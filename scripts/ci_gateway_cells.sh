#!/usr/bin/env bash
# The gateway-cells job of pr-test-rust.yml: runs the documents and cells, writes the job summary.
#
#   ci_gateway_cells.sh run <harness> <run folder> <advisory: true|false>
#   ci_gateway_cells.sh summary <run folder>
#
# run: the documents run in <run folder>/documents, then the cells unless that run could not be
# made. The worse status stands as the harness's: a run not made or a cleanup failure outranks a
# failed case.
# The harness's output goes to the job log and the log <run folder>.txt, the harness's exit
# status to $GITHUB_OUTPUT, and the harness's and the logs' statuses and whether that output was
# written to <run folder>.status. It exits 0 when every cell passed, and when a cell failed
# (harness exit 1) on an advisory run: outside a pull request the release check reads this job.
# Every other harness status (including exit 3 when bed cleanup failed) fails it, as does any of
# those writes that fails.
#
# summary: says in $GITHUB_STEP_SUMMARY which cells failed, or why the run step failed, and warns
# on the job log when a cell failed. It does not fail on a file the run step did not leave, and
# fails when its own writes fail. The workflow writes the summary of a job whose cells never ran.
# scripts/tests/test_ci_gateway_cells.py holds both to every event and outcome of the job.
set -uo pipefail

run() {
    local harness=$1 out=$2 advisory=$3 output=written
    {
        "$harness" documents --out "$out/documents"
        documents=$?
        # Its error stays last in the log, where the summary's tail shows it.
        [ "$documents" -le 1 ] || exit "$documents"
        "$harness" run --out "$out"
        cells=$?
        if [ "$cells" = 0 ]; then exit "$documents"; fi
        exit "$cells"
    } 2>&1 | tee "$out.txt"
    local statuses=("${PIPESTATUS[@]}")
    set -e
    echo "harness=${statuses[0]}" >> "$GITHUB_OUTPUT" || output=failed
    printf 'harness=%s\nlog=%s\noutput=%s\n' "${statuses[0]}" "${statuses[1]}" "$output" \
        > "$out.status"
    if [ "$output" != written ] || [ "${statuses[1]}" != 0 ]; then
        exit 1
    fi
    if [ "${statuses[0]}" = 1 ] && [ "$advisory" = true ]; then
        exit 0
    fi
    exit "${statuses[0]}"
}

summary() {
    local out=$1 harness="" log="" output="" line
    if [ -f "$out.status" ]; then
        while IFS= read -r line; do
            case "$line" in
                harness=*) harness=${line#harness=} ;;
                log=*) log=${line#log=} ;;
                output=*) output=${line#output=} ;;
            esac
        done < "$out.status"
    fi
    local text
    text=$(
        echo '### Behaviour cells'
        echo '```text'
        if [ -z "$harness" ]; then
            echo 'The run step ended before it wrote its statuses: it ran out of time,'
            echo 'or the write failed.'
            tail -n 20 "$out.txt" 2>/dev/null
        elif [ "$output" != written ]; then
            echo "The harness exited $harness, and the step could not write its output."
            grep -E '^(FAIL |     - |[0-9]+ cells?: )' "$out.txt" 2>/dev/null
        elif [ "$log" != 0 ]; then
            echo "The harness exited $harness, and its output could not be written in full."
        elif [ "$harness" = 1 ]; then
            grep -E '^(FAIL |     - |[0-9]+ cells?: )' "$out.txt"
        elif [ "$harness" = 3 ]; then
            echo "Bed cleanup failed after the run: the harness exited $harness."
            grep -E '^(FAIL |     - |[0-9]+ cells?: )' "$out.txt" 2>/dev/null
            tail -n 20 "$out.txt" 2>/dev/null
        else
            echo "The run could not be made: the harness exited $harness."
            tail -n 20 "$out.txt" 2>/dev/null
        fi
        echo '```'
    )
    printf '%s\n' "$text" >> "$GITHUB_STEP_SUMMARY" || return 1
    if [ "$harness" = 1 ] && [ "$log" = 0 ] && [ "$output" = written ]; then
        echo "::warning::A behaviour cell failed; the job summary names it."
    fi
}

case "${1:-}" in
    run) shift; run "$@" ;;
    summary) shift; summary "$@" ;;
    *)
        echo "usage: ci_gateway_cells.sh run <harness> <run folder> <advisory>" >&2
        echo "       ci_gateway_cells.sh summary <run folder>" >&2
        exit 2 ;;
esac
