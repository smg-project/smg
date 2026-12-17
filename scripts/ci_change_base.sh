#!/usr/bin/env bash
# Print the commit the checked-out change was made on, which the PR Test workflow hands to
# ci_comments_only.py and ci_version_only.py. Nothing printed means no base, and every lane runs.
#
# Usage: ci_change_base.sh <event name> <github.event.before>
#
# A pull request's checkout is the merge commit GitHub made, so its base is that commit's first
# parent. The event's pull_request.base.sha can be an older commit of the base branch, and a diff
# from it holds what others merged in between. Any other event's base is the tip it replaced.
set -euo pipefail

if [ "$1" != pull_request ]; then
  printf '%s\n' "$2"
  exit 0
fi

# The commit object names its parents in a checkout of depth 1 too, where `HEAD^1` resolves to
# nothing. Two parents are required: the first parent of a branch's own commit would leave the
# branch's earlier commits out of the diff.
git cat-file commit HEAD | awk '
  /^$/ { message = 1 }
  !message && /^parent / { parents[++count] = $2 }
  END {
    if (count == 2) print parents[1]
    else print "ci_change_base: the checkout is not a merge commit" > "/dev/stderr"
  }'
