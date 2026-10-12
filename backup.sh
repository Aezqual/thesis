#!/usr/bin/env bash
# Back up ~/thesis to GitHub: stage everything, commit if anything changed, push.
set -euo pipefail
cd "$(dirname "$0")"

git add -A
if git diff --cached --quiet; then
    echo "No changes to commit."
else
    git commit -m "Backup $(date '+%Y-%m-%d %H:%M:%S')"
fi
git push origin main
