#!/usr/bin/env bash
# Publish the website (built frontend + precomputed data) to the gh-pages
# branch, which GitHub Pages serves. Commits on top of the current branch so
# unchanged files (the frontend, Cesium assets) are not re-uploaded; once a
# week the branch is squashed to a single commit to keep the repo small.
#   scripts/publish.sh <data_dir> <kind: daily|watch>
set -euo pipefail
DATA=${1:?data dir}
KIND=${2:-daily}
REPO_URL="https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
WORK=$(mktemp -d)
if git clone -q --depth 1 -b gh-pages "$REPO_URL" "$WORK/site" 2>/dev/null; then
  FRESH=0
else
  mkdir -p "$WORK/site" && git -C "$WORK/site" init -q -b gh-pages && FRESH=1
fi
cd "$WORK/site"
git config user.name "kessler-bot"
git config user.email "kessler-bot@users.noreply.github.com"
if [ -d "$GITHUB_WORKSPACE/frontend/dist" ]; then
  # replace the app shell but keep data/ (overlaid below)
  find . -mindepth 1 -maxdepth 1 ! -name .git ! -name data -exec rm -rf {} +
  cp -r "$GITHUB_WORKSPACE/frontend/dist/." .
elif [ ! -f index.html ]; then
  cp "$GITHUB_WORKSPACE/scripts/placeholder.html" index.html
fi
mkdir -p data
cp -r "$GITHUB_WORKSPACE/$DATA/." data/
rm -f data/conjunctions_full.csv.gz   # served from the data release instead (see workflow)
touch .nojekyll
git add -A
git commit -qm "$KIND $(date -u +%FT%TZ)" || { echo "nothing to publish"; exit 0; }
if [ "$KIND" = "daily" ] && { [ "$(date -u +%u)" = "7" ] || [ "$FRESH" = "1" ]; }; then
  git checkout -q --orphan squashed && git commit -qm "site $(date -u +%FT%TZ) (weekly squash)"
  git push -qf "$REPO_URL" squashed:gh-pages
else
  git push -q "$REPO_URL" gh-pages
fi
echo "published to gh-pages"
