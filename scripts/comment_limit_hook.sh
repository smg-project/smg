#!/usr/bin/env bash
# The pre-push hook comment-limit: the comment limits as a warning. A check that cannot run, such
# as in a clone without origin/main, prints one line and lets the push go on.
set -uo pipefail

# pre-commit names the commit being pushed; outside a push the hook reads the checkout
pushed=${PRE_COMMIT_TO_REF:-HEAD}
errors=$(mktemp)
trap 'rm -f "$errors"' EXIT
if ! python3 "$(dirname "$0")/check_comment_limit.py" -C . --warn origin/main "$pushed" 2> "$errors"; then
  echo "comment-limit: the check could not run: $(tail -n 1 "$errors")"
fi
exit 0
