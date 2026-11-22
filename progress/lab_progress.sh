#!/usr/bin/env bash
# Upload progress pages to a private GitHub repository. Two profiles:
#   lab      Aezqual/lab-progress     everything (BoundFormer, PairHGT notebook, molbench, PC status); only for the user
#   pairhgt  Aezqual/pairhgt-results  the PairHGT notebook's runs only, to share with teammates
# Run by cron every 15 minutes and after a boot (crontab lines tagged "lab-progress-upload").
# Each profile pushes with its own deploy key (write access to that one repository only), so it works after a
# power cut without anyone logging in. Each upload replaces the previous one (one commit, force-pushed).
#   ./lab_progress.sh [lab|pairhgt]     build and upload now
#   tail outputs/lab_progress/upload.log   (or outputs/pairhgt_results/upload.log)
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
PROFILE=${1:-lab}
case "$PROFILE" in
  lab)     BASE=/home/student/thesis/outputs/lab_progress;     NAME=lab-progress;    ARGS=() ;;
  pairhgt) BASE=/home/student/thesis/outputs/pairhgt_results;  NAME=pairhgt-results; ARGS=(--only pairhgt) ;;
  *) echo "unknown profile $PROFILE (lab or pairhgt)"; exit 2 ;;
esac
REPO=$BASE/repo
LOG=$BASE/upload.log
KEY=/home/student/.ssh/${NAME//-/_}_deploy
PY=/home/student/miniconda3/envs/thesis/bin/python
PAGES=/home/student/thesis/progress/lab_progress.py
REMOTE=git@github.com:Aezqual/$NAME.git
export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20"

mkdir -p "$BASE"
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 1000000 ]; then
  tail -n 500 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi
exec >> "$LOG" 2>&1
exec 9> "$BASE/.lock"
flock -n 9 || { echo "$(date '+%F %T') previous upload still running; skipped"; exit 0; }

if [ ! -d "$REPO/.git" ]; then
  git init -q -b main "$REPO" && git -C "$REPO" remote add origin "$REMOTE"
fi
nice -n 19 "$PY" -I "$PAGES" --out "$REPO" "${ARGS[@]}" || { echo "$(date '+%F %T') page build failed"; exit 1; }

# never upload anything that looks like a credential
if grep -rIlE 'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_|BEGIN [A-Z ]*PRIVATE KEY|KGAT_[A-Za-z0-9]|xox[baprs]-' \
     --exclude-dir=.git "$REPO"; then
  echo "$(date '+%F %T') possible secret in the pages above; upload stopped"; exit 1
fi
# the shared repository must never carry the user's own experiments
if [ "$PROFILE" = pairhgt ] && grep -rIliE 'boundformer|molbench|b[1-6]_(gps|pair|single|ensemble|input)|c2_local|g(0[1-9]|10)_' \
     --exclude-dir=.git "$REPO"; then
  echo "$(date '+%F %T') text from other experiments in the shared pages above; upload stopped"; exit 1
fi

cd "$REPO" || exit 1
git add -A
tree=$(git write-tree)
commit=$(echo "Lab PC status $(date '+%F %H:%M')" | git commit-tree "$tree") || exit 1
git update-ref refs/heads/main "$commit"
if timeout 120 git push -q -f origin main; then
  echo "$(date '+%F %T') uploaded"
else
  echo "$(date '+%F %T') push failed (network or key)"; exit 1
fi
git reflog expire --expire=now --all && git gc -q --prune=now
