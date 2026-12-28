#!/usr/bin/env bash
# Publish only build output. Keep the source branch, index and worktree intact.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
test -s dist/index.html && test -s dist/engine.wasm && test -e dist/.nojekyll || {
  echo 'Missing release files. Run npm run build.' >&2
  exit 1
}

git_dir=$(git rev-parse --absolute-git-dir)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/index" "$scratch/index.lock"; rmdir "$scratch"' EXIT
tree=$(
  cd dist
  export GIT_DIR="$git_dir" GIT_WORK_TREE="$PWD" GIT_INDEX_FILE="$scratch/index"
  git add -f -- .
  git write-tree
)
branch=refs/heads/gh-pages
remote=$(git ls-remote --heads origin "$branch")
parents=()
if [[ -n "$remote" ]]; then
  git fetch origin "$branch"
  parent=$(git rev-parse FETCH_HEAD)
  if [[ "$(git rev-parse "$parent^{tree}")" == "$tree" ]]; then
    echo 'Pages already has this build.'
    exit 0
  fi
  parents=(-p "$parent")
fi
commit=$(git commit-tree "$tree" "${parents[@]}" -m "Build Pages for $(git rev-parse --short HEAD)")
git push origin "$commit:$branch"
