#!/usr/bin/env bash
# Render SMG sets with known pod templates. With --against, compare sets present at
# both revisions byte for byte. Set CHART to a local chart path or archive to run offline.
#
#   scripts/k8s-runner-resources/check-runner-values.sh [--against <rev>] [<set>...]
#
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
chart=${CHART:-oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set}
version=${CHART_VERSION:-0.14.2}
against=""
if [ "${1:-}" = "--against" ]; then against=$2; shift 2; fi
sets=("$@")
requested=$#
if [ "$requested" -eq 0 ]; then
  for f in "$here"/runner-values-*.yaml; do
    case "$f" in *-gpu-base.yaml|*-bellwether-record.yaml) continue ;; esac
    f=${f##*/runner-values-}; sets+=("${f%.yaml}")
  done
fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
if [ -n "$against" ]; then
  mkdir "$tmp/rev"
  git -C "$here" ls-tree --name-only "$against" -- . > "$tmp/files"
  if grep -q '^runner-values-.*\.yaml$' "$tmp/files"; then
    git -C "$here" archive "$against" 'runner-values-*.yaml' | tar -xf - -C "$tmp/rev"
  fi
fi
version_flag=(); case "$chart" in oci://*) version_flag=(--version "$version");; esac
render() {
  local dir=$1 set=$2 file=$3 repo_values
  local values=()
  case "$file" in
    *-cpu.yaml|*-review.yaml) repo_values="runner-values-${set##*-}.yaml" ;;
    *)
      # Revisions before the GPU base split have standalone values.
      if [[ $dir == "$here" || -f "$dir/runner-values-gpu-base.yaml" ]]; then
        values+=(-f "$dir/runner-values-gpu-base.yaml")
      fi
      repo_values="runner-values-${set#smg-org-}.yaml"
      ;;
  esac
  if [[ $set == smg-org-* ]]; then
    values+=(-f "$dir/$repo_values")
  fi
  values+=(-f "$dir/$file")
  helm template "$set" "$chart" ${version_flag[@]+"${version_flag[@]}"} --namespace actions-runner-system "${values[@]}"
}
rc=0
for set in "${sets[@]}"; do
  case "$set" in cpu|review) set="k8s-runner-$set" ;; esac
  if [ "$set" = smg-org-runner-cpu ]; then
    echo "$set: skipped (live pod template is unverified)"
    if [ "$requested" -ne 0 ]; then rc=1; fi
    continue
  fi
  file="runner-values-${set#k8s-runner-}.yaml"
  render "$here" "$set" "$file" > "$tmp/$set.new.yaml"
  if [ -z "$against" ]; then
    echo "$set: rendered ($(wc -l < "$tmp/$set.new.yaml") lines)"
    continue
  elif [ ! -f "$tmp/rev/$file" ]; then
    echo "$set: rendered (new since $against)"
    continue
  fi
  render "$tmp/rev" "$set" "$file" > "$tmp/$set.old.yaml"
  if cmp -s "$tmp/$set.old.yaml" "$tmp/$set.new.yaml"; then
    echo "$set: renders byte-equal to $against ($(wc -l < "$tmp/$set.new.yaml") lines)"
  else
    echo "$set: RENDER DIFFERS from $against"; diff "$tmp/$set.old.yaml" "$tmp/$set.new.yaml" || true; rc=1
  fi
done
exit $rc
