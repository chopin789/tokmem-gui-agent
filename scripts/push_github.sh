#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GITHUB_USERNAME="${GITHUB_USERNAME:-chopin789}"
GITHUB_REPO="${GITHUB_REPO:-gui-agent}"
BRANCH="${BRANCH:-main}"
PROXY="${PROXY:-http://127.0.0.1:7897}"
TOKEN_FILE="${GITHUB_TOKEN_FILE:-$ROOT/.github_token}"
REMOTE_URL="https://github.com/${GITHUB_USERNAME}/${GITHUB_REPO}.git"

usage() {
  cat <<'USAGE'
Usage:
  scripts/push_github.sh
  scripts/push_github.sh --commit "commit message"

Token:
  Put a GitHub Personal Access Token in .github_token, or export GITHUB_TOKEN.
  .github_token is ignored by Git.

Environment overrides:
  GITHUB_USERNAME=chopin789
  GITHUB_REPO=gui-agent
  BRANCH=main
  PROXY=http://127.0.0.1:7897
USAGE
}

COMMIT_MESSAGE=""
case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --commit)
    shift
    COMMIT_MESSAGE="${1:-}"
    if [ -z "$COMMIT_MESSAGE" ]; then
      echo "error: --commit requires a commit message" >&2
      exit 2
    fi
    ;;
  "")
    ;;
  *)
    echo "error: unknown argument: $1" >&2
    usage >&2
    exit 2
    ;;
esac

if [ -n "${GITHUB_TOKEN:-}" ]; then
  export GITHUB_TOKEN
elif [ -f "$TOKEN_FILE" ]; then
  export GITHUB_TOKEN_FILE="$TOKEN_FILE"
else
  cat >&2 <<EOF
error: GitHub token not found.

Create a local token file:
  printf '%s\n' 'YOUR_GITHUB_PAT' > .github_token
  chmod 600 .github_token

Or export:
  export GITHUB_TOKEN='YOUR_GITHUB_PAT'
EOF
  exit 2
fi

if [ -n "$COMMIT_MESSAGE" ]; then
  git add -A
  oversized="$(
    git diff --cached --name-only -z --diff-filter=ACMRT \
      | xargs -0 -r du -b \
      | awk '$1 > 90000000 { print }'
  )"
  if [ -n "$oversized" ]; then
    echo "error: staged files larger than 90MB:" >&2
    echo "$oversized" >&2
    echo "fix .gitignore or unstage these files before pushing." >&2
    exit 1
  fi
  if ! git diff --cached --quiet; then
    git commit -m "$COMMIT_MESSAGE"
  else
    echo "no staged changes to commit"
  fi
fi

ASKPASS="$(mktemp)"
cleanup() {
  rm -f "$ASKPASS"
}
trap cleanup EXIT

cat > "$ASKPASS" <<'ASKPASS_SCRIPT'
#!/usr/bin/env bash
case "$1" in
  *Username*)
    printf '%s\n' "${GITHUB_USERNAME:-chopin789}"
    ;;
  *Password*)
    if [ -n "${GITHUB_TOKEN:-}" ]; then
      printf '%s\n' "$GITHUB_TOKEN"
    elif [ -n "${GITHUB_TOKEN_FILE:-}" ]; then
      tr -d '\r\n' < "$GITHUB_TOKEN_FILE"
      printf '\n'
    else
      exit 1
    fi
    ;;
  *)
    exit 1
    ;;
esac
ASKPASS_SCRIPT
chmod 700 "$ASKPASS"

unset SSH_ASKPASS
unset VSCODE_GIT_ASKPASS_MAIN
unset VSCODE_GIT_ASKPASS_NODE
unset VSCODE_GIT_ASKPASS_EXTRA_ARGS

git config --local "lfs.${REMOTE_URL}/info/lfs.locksverify" false

export GITHUB_USERNAME
export GIT_ASKPASS="$ASKPASS"
export GIT_TERMINAL_PROMPT=0
export GCM_INTERACTIVE=never
export GIT_LFS_SKIP_PUSH=1

git \
  -c credential.helper= \
  -c core.askPass="$ASKPASS" \
  -c http.proxy="$PROXY" \
  -c https.proxy="$PROXY" \
  push -u "$REMOTE_URL" "$BRANCH"
