#!/usr/bin/env bash
# Print the commit the checked-out change was made on, which the PR Test workflow hands to
# ci_comments_only.py and ci_version_only.py. Nothing printed means no base, and every lane runs.
#
# Usage: ci_change_base.sh <event name> <github.event.before> <github.event.pull_request.head.sha>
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
# nothing. GitHub's merge commit has the pull request's head as its second parent. A branch's own
# commit, or its own merge of the base branch, does not, and its first parent would leave the
# branch's earlier commits out of the diff. Should a push land between the event and the checkout
# and the two heads differ, there is no base either.
git cat-file commit HEAD | awk -v head="$3" '
  /^$/ { message = 1 }
  !message && /^parent / { parents[++count] = $2 }
  END {
    if (count != 2) problem = "is not a merge commit"
    else if (parents[2] != head) problem = "merges " parents[2] ", not the pull request\047s head " head
    if (problem) print "ci_change_base: the checkout " problem > "/dev/stderr"
    else print parents[1]
  }'
