#!/usr/bin/env bash
# Run once a day by cron. Commits only when something changed.
set -euo pipefail
cd "$(dirname "$0")/.."

date -u "+--- %Y-%m-%d %H:%M UTC"
git pull --quiet --rebase
.venv/bin/python -B scripts/daily_changes.py

if [ -f changes/changes.csv ]; then
    git add changes/changes.csv
fi
if git diff --cached --quiet; then
    echo "no change, nothing to commit"
else
    git commit --quiet -m "Data: drug status changes $(date -u +%F)"
    git push --quiet
    echo "pushed"
fi
