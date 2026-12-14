#!/usr/bin/env bash
# The shadow log's branch (shadow.py). The shadow's record job keeps its
# lines on the branch shadow-log, never on main, so the live runs' commits
# (commit_and_push.sh) never race it. Modelled on commit_and_push.sh, with
# the branch fixed.
#
#   bash scripts/shadow_log.sh open <dir>
#     <dir> is a checkout of this repository that can push. Switches it to
#     shadow-log; before the first record run, when the branch does not
#     exist yet, makes shadow-log an orphan branch with an empty shadow/.
#   bash scripts/shadow_log.sh push <dir> "<commit message>"
#     Commits shadow/*.jsonl, pulls with rebase when the branch exists on
#     origin, and pushes HEAD:shadow-log. 3 tries. It never forces a push:
#     a push that would drop a line already on the branch fails instead.
set -euo pipefail

branch="shadow-log"
command="${1:-}"
dir="${2:-}"
if [ -z "$command" ] || [ -z "$dir" ]; then
  echo "Usage: shadow_log.sh open <dir> | shadow_log.sh push <dir> \"<message>\"" >&2
  exit 2
fi
cd "$dir"

# A rebase needs a committer too, so set the identity for every git command.
export GIT_AUTHOR_NAME="github-actions[bot]"
export GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

on_origin() {
  git ls-remote --exit-code --heads origin "$branch" >/dev/null 2>&1
}

case "$command" in
  open)
    if on_origin; then
      git fetch --quiet origin "+refs/heads/$branch:refs/remotes/origin/$branch"
      git switch --quiet -C "$branch" "origin/$branch"
      echo "On $branch."
    else
      # No tracked file of main is kept: the branch holds the shadow's lines only.
      git switch --quiet --orphan "$branch"
      # Two appends to one file keep both sides' lines, as on main.
      printf 'shadow/*.jsonl merge=union\n' > .gitattributes
      echo "Made $branch, an orphan branch."
    fi
    mkdir -p shadow
    ;;
  push)
    message="${3:-}"
    if [ -z "$message" ]; then
      echo "push needs a commit message." >&2
      exit 2
    fi
    # symbolic-ref also names an orphan branch that has no commit yet.
    if [ "$(git symbolic-ref --quiet --short HEAD 2>/dev/null || true)" != "$branch" ]; then
      echo "The checkout is not on $branch, so nothing is pushed." >&2
      exit 1
    fi
    # Lines are only ever added, so never stage a deletion.
    for path in .gitattributes shadow/*.jsonl; do
      if [ -e "$path" ]; then
        git add --ignore-removal -- "$path"
      fi
    done
    if git diff --cached --quiet; then
      echo "Nothing new to commit."
      exit 0
    fi
    git commit --quiet -m "$message"
    for attempt in 1 2 3; do
      if { ! on_origin || git pull --rebase --quiet origin "$branch"; } &&
        git push --quiet origin "HEAD:$branch"; then
        echo "Pushed to $branch."
        exit 0
      fi
      git rebase --abort 2>/dev/null || true
      echo "Push attempt $attempt failed. Trying again."
      sleep $((attempt * 10))
    done
    echo "Could not push after 3 attempts." >&2
    exit 1
    ;;
  *)
    echo "Unknown command: $command (open or push)." >&2
    exit 2
    ;;
esac
