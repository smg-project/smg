#!/usr/bin/env bash
# The gateway-cells job of pr-test-rust.yml: runs the documents and cells, writes the job summary.
#
#   ci_gateway_cells.sh run <harness> <run folder> <advisory: true|false>
#   ci_gateway_cells.sh summary <run folder>
#
# run: the documents run in <run folder>/documents. A passing run also verifies the document
# tests against the built gateway. A run or verification error outranks a failed case.
# Output goes to the job log and <run folder>.txt. The checks' status goes to $GITHUB_OUTPUT.
# The checks' and log's statuses and whether the output was written go to <run folder>.status.
# Exit 1 from a failed case is advisory outside pull requests, since releases read this job.
# A run or verification error, or a failed write, fails it on every event.
#
# summary: says in $GITHUB_STEP_SUMMARY which cells failed, or why the run step failed, and warns
# on the job log when a cell failed. It does not fail on a file the run step did not leave, and
# fails when its own writes fail. The workflow writes the summary of a job whose cells never ran.
# scripts/tests/test_ci_gateway_cells.py holds both to every event and outcome of the job.
set -uo pipefail

run() {
    local harness=$1 out=$2 advisory=$3 output=written
    {
        echo 'Policy documents:'
        "$harness" documents --out "$out/documents"
        documents=$?
        # Its error stays last in the log, where the summary's tail shows it.
        [ "$documents" -le 1 ] || exit "$documents"
        if [ "$documents" = 0 ] && ! cargo test --locked --profile dev -p gateway-e2e \
            --lib documents::tests -- --ignored; then
            echo 'The real-gateway document tests failed.'
            exit 2
        fi
        echo 'Behaviour cells:'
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
    local results='^(Policy documents:$|Behaviour cells:$|FAIL |     - |[0-9]+ cells?: )'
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
        echo '### Gateway end-to-end checks'
        echo '```text'
        if [ -z "$harness" ]; then
            echo 'The run step ended before it wrote its statuses: it ran out of time,'
            echo 'or the write failed.'
            tail -n 20 "$out.txt" 2>/dev/null
        elif [ "$output" != written ]; then
            echo "The checks reported status $harness, and the step could not write its output."
            grep -E "$results" "$out.txt" 2>/dev/null
        elif [ "$log" != 0 ]; then
            echo "The checks reported status $harness, and their output could not be written in full."
        elif [ "$harness" = 1 ]; then
            grep -E "$results" "$out.txt"
        else
            echo "The run could not be made (status $harness)."
            tail -n 20 "$out.txt" 2>/dev/null
        fi
        echo '```'
    )
    printf '%s\n' "$text" >> "$GITHUB_STEP_SUMMARY" || return 1
    if [ "$harness" = 1 ] && [ "$log" = 0 ] && [ "$output" = written ]; then
        echo '::warning::A gateway end-to-end check failed. The job summary names it.'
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
