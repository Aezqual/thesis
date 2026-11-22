#!/usr/bin/env bash
# The lab PC's GPU rotation (BoundFormer B1 + B4, seed 101; PairHGT notebook, 4 arms x 5 seeds; 6-hour turns).
#   ./lab_rotation.sh status     what runs now, what is next, the controller's last lines
#   ./lab_rotation.sh watch      the same plus RAM, GPU and the latest training log, refreshed every 30 s
#   ./lab_rotation.sh log        follow the training log of the model on the GPU (switches with each turn)
#   ./lab_rotation.sh stop       finish the current turn, then stop (the conformer build stops too)
#   ./lab_rotation.sh stop-now   stop the current turn now; every run resumes later from its last checkpoint
#   ./lab_rotation.sh resume     undo a stop; cron starts the controller again within 5 minutes
#   GPU cooler (gpu_cooler.py, cron every minute): touch ~/thesis/outputs/lab_runs/COOLER_OFF to switch it off, rm it to switch on
#   ./lab_rotation.sh ensure     (cron, every 5 min and after a boot) start the controller unless it runs,
#                                was stopped, or everything is done
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
LR=/home/student/thesis/outputs/lab_runs
PY=/home/student/miniconda3/envs/thesis/bin/python
CTRL=/home/student/thesis/labrun/lab_rotation.py
mkdir -p "$LR"

case "${1:-status}" in
  ensure)
    [ -e "$LR/STOP" ] && exit 0
    [ -e "$LR/markers/all.done" ] && exit 0
    exec 9> "$LR/.controller.lock"
    flock -n 9 || exit 0
    exec "$PY" -u "$CTRL" >> "$LR/rotation.log" 2>&1 ;;
  watch)
    while true; do
      clear; date '+%Y-%m-%d %H:%M:%S   (refreshes every 30 s; Ctrl+C only stops watching, never the training)'
      free -m | awk '/Mem:/{printf "RAM: %.1f GB free of %.0f GB", $7/1024, $2/1024} /Swap:/{printf " | swap used %.1f GB", $3/1024}'
      nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' '{printf " | GPU %s C, %s%% busy, %.1f GB, %s W\n", $1, $2, $3/1024, $4}'
      cat "$LR/cooler.txt" 2>/dev/null
      cat "$LR/queue.txt" 2>/dev/null || echo "(no queue yet)"
      f=$(ls -t "$LR"/logs/boundformer_ogbg*.log "$LR"/logs/pairhgt_*.log 2>/dev/null | head -1)
      if [ -n "$f" ]; then
        echo; echo "--- latest log: $(basename "$f")"
        tr '\r' '\n' < "$f" | grep -v '^[[:space:]]*$' | grep -vE 'it/s\]|s/it\]' | tail -n 25 | cut -c1-200
      fi
      sleep 30
    done ;;
  log)
    # follow the training log of whatever model is on the GPU; switches when the next turn starts
    cur=""; tp=""
    trap '[ -n "$tp" ] && { pkill -P "$tp"; kill "$tp"; } 2>/dev/null; exit 0' INT TERM
    while true; do
      f=$(ls -t "$LR"/logs/boundformer_ogbg*.log "$LR"/logs/pairhgt_*.log 2>/dev/null | head -1)
      if [ -n "$f" ] && [ "$f" != "$cur" ]; then
        [ -n "$tp" ] && { pkill -P "$tp"; kill "$tp"; } 2>/dev/null
        cur=$f; echo; echo "===== following $(basename "$f") (Ctrl+C stops watching, never the training) ====="
        ( tail -n 40 -F "$f" | stdbuf -oL tr '\r' '\n' | grep --line-buffered -vE 'it/s\]|s/it\]|^[[:space:]]*$' ) &
        tp=$!
      fi
      sleep 30
    done ;;
  status)
    cat "$LR/queue.txt" 2>/dev/null || echo "(no queue yet)"
    echo; echo "--- controller log:"; tail -n 12 "$LR/rotation.log" 2>/dev/null ;;
  stop)
    touch "$LR/STOP"; echo "Stop requested: the current turn finishes (at most 6 h), then the controller stops." ;;
  stop-now)
    touch "$LR/STOP" "$LR/STOP_NOW"; echo "Stopping the current turn within a minute; runs resume from their last checkpoint." ;;
  resume)
    rm -f "$LR/STOP" "$LR/STOP_NOW"; echo "Resumed: cron starts the controller within 5 minutes." ;;
  *) echo "usage: $0 status|watch|log|stop|stop-now|resume|ensure"; exit 2 ;;
esac
