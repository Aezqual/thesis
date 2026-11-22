#!/usr/bin/env bash
# Training runner for ogbg-molpcba. Plans run one after another, in QUEUE order; each has its own
# folder and results CSV:
#   outputs/screen_pcba   12-model screen, seed 28, 100 epochs
#   outputs/pcba_200ep    g09, g10, g07, seed 28, 200 epochs, more dropout (recipe long200)
# The next plan starts by itself when the previous one is complete. After a power cut, each run
# continues from its last checkpoint.
#   ./run_screen.sh                 start / resume the current plan; started via cron, so it keeps
#                                   running after you log out
#   ./run_screen.sh status          all plans: progress table, latest epochs, remaining time
#   ./run_screen.sh watch           the same, refreshed every 10 s (Ctrl+C closes the view only)
#   ./run_screen.sh log             live training output, one line per epoch; follows each new run
#                                   and plan (Ctrl+C closes the view only; training continues)
#   ./run_screen.sh events          controller events of the current plan: runs started, finished, failed
#   ./run_screen.sh stop            checkpoint the running job and stop; nothing restarts by itself
#                                   until you start it again (or the PC reboots, with autostart on)
#   ./run_screen.sh parallel N      run up to N jobs at once (a running controller picks it up)
#   ./run_screen.sh add-seeds --models g09_triad_refiner --seeds 87 11
#                                   same config and budget, appended to the current plan's CSV
#   ./run_screen.sh csv             rebuild the current plan's CSV
#   ./run_screen.sh autostart on|off  resume 2 minutes after every boot, and start the next plan when
#                                   one finishes (user crontab)
# Optional overrides (used for tests): SCREEN_WORK=<folder> SCREEN_SESSION=<tmux name> pick one plan.
set -euo pipefail
cd "$(dirname "$0")"

PY="$HOME/.cache/molbench_tmp/molbench-env-7d940a59e32ee1c0/bin/python"  # pinned env of the config-A runs
DRIVER="src/screen_pcba.py"
SELF="$PWD/run_screen.sh"
# Plans in run order, as folder:tmux-session.
read -r -a QUEUE <<<"${SCREEN_QUEUE:-outputs/screen_pcba:screen outputs/pcba_200ep:pcba200}"
QUEUE_LOG="$PWD/outputs/run_queue.log"

ANY_CTRL='screen_pcba[.]py --work [^ ]+ run'
ANY_WORKER='screen_pcba[.]py --work [^ ]+ worker'
any_running() { pgrep -f "$ANY_CTRL" >/dev/null || pgrep -f "$ANY_WORKER" >/dev/null; }
plan_state() { "$PY" "$DRIVER" --work "$1" state 2>/dev/null || echo missing; }

# Prints "<folder> <session>": the plan that is running, else the first unfinished one, else the last one.
pick_plan() {
    local entry w s last=""
    for entry in "${QUEUE[@]}"; do
        w=$(realpath -m "${entry%%:*}"); s=${entry##*:}
        if pgrep -f "screen_pcba[.]py --work $w (run|worker)" >/dev/null; then echo "$w $s"; return; fi
    done
    for entry in "${QUEUE[@]}"; do
        w=$(realpath -m "${entry%%:*}"); s=${entry##*:}
        [ -f "$w/plan.json" ] || continue
        last="$w $s"
        if [ "$(plan_state "$w")" != complete ]; then echo "$w $s"; return; fi
    done
    echo "${last:-$(realpath -m outputs/screen_pcba) screen}"
}

if [ -n "${SCREEN_WORK:-}" ]; then
    WORK="$(realpath -m "$SCREEN_WORK")"
    SESSION="${SCREEN_SESSION:-}"
    if [ -z "$SESSION" ]; then
        SESSION=screen
        for entry in "${QUEUE[@]}"; do
            [ "$(realpath -m "${entry%%:*}")" = "$WORK" ] && SESSION=${entry##*:}
        done
    fi
else
    read -r WORK SESSION < <(pick_plan)
    SESSION="${SCREEN_SESSION:-$SESSION}"
fi
CTRL="screen_pcba[.]py --work $WORK run"
WORKERS="screen_pcba[.]py --work $WORK worker"

driver() { "$PY" "$DRIVER" --work "$WORK" "$@"; }
running() { tmux has-session -t "$SESSION" 2>/dev/null || any_running; }

NOISE='UserWarning|raw_cnt = |_execution_engine|^[[:space:]]*$'
RUN_RE='--work ([^ ]+) worker --model ([^ ]+) --seed ([0-9]+)'
AWK=(awk)
if awk -W version 2>&1 | grep -qi mawk; then AWK=(awk -W interactive); fi  # mawk otherwise waits for big input blocks

# Prints "<plan folder> <model>_seed<N> <pid>" for the running training worker of any plan; fails if none.
active_run() {
    local pid args
    pid=$(pgrep -f "$ANY_WORKER" | head -n 1 || true)
    [ -n "$pid" ] || return 1
    args=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
    [[ $args =~ $RUN_RE ]] || return 1
    echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}_seed${BASH_REMATCH[3]} $pid"
}

# Decides what the queue starts: prints "<folder> <session>" or nothing. Mode "boot" also resumes a
# plan that was interrupted; "periodic" only starts a plan that never ran, after all earlier ones are
# complete, so a manual stop is never undone by the timer.
next_plan() {
    local mode=$1 entry w s st
    for entry in "${QUEUE[@]}"; do
        w=$(realpath -m "${entry%%:*}"); s=${entry##*:}
        st=$(plan_state "$w")
        case "$st" in
            missing | complete) continue ;;
            unstarted) echo "$w $s"; return ;;
            *) [ "$mode" = boot ] && echo "$w $s"; return ;;
        esac
    done
}

# Drops warning noise and shortens the per-epoch lines; other lines pass through unchanged.
pretty() {
    grep --line-buffered -a -v -E "$NOISE" | "${AWK[@]}" '
        / validation ap=/ {
            for (i = 1; i <= NF; i++) if (split($i, kv, "=") == 2) v[kv[1]] = kv[2]
            printf "%-22s epoch %3s  valid AP %s  loss %s  lr %-7s %5.1f min%s\n", $2, v["epoch"],
                   substr(v["ap"], 1, 6), substr(v["loss"], 1, 6), v["lr"], v["epoch_seconds"] / 60,
                   (v["stale"] == "0" ? "  new best" : "")
            fflush(); next
        }
        { print; fflush() }'
}

start_direct() {
    mkdir -p "$WORK/logs"
    tmux new-session -d -s "$SESSION" "'$PY' -u '$DRIVER' --work '$WORK' run"
}
# Processes started from the desktop (terminal, VS Code) belong to the login session and are stopped
# when you log out. Processes started by cron are not, so a desktop start is handed over to cron.
in_desktop_session() { grep -q "user@" /proc/self/cgroup 2>/dev/null; }
HANDOVER_TAG="molbench-screen-handover-$SESSION"
remove_handover() { { crontab -l 2>/dev/null | grep -v -F "$HANDOVER_TAG" || true; } | crontab -; }

case "${1:-start}" in
    start)
        if running; then
            echo "Already running. Progress: ./run_screen.sh status"
            exit 0
        fi
        if in_desktop_session && [ "${SCREEN_DIRECT:-0}" != 1 ]; then
            mkdir -p "$WORK/logs"
            entry="* * * * * cd '$PWD' && SCREEN_WORK='$WORK' SCREEN_SESSION='$SESSION' ./run_screen.sh cron-start >> '$WORK/logs/autostart.log' 2>&1  # $HANDOVER_TAG"
            { crontab -l 2>/dev/null | grep -v -F "$HANDOVER_TAG" || true; echo "$entry"; } | crontab -
            echo "Handing the start of $(basename "$WORK") to cron so training keeps running after you log out (takes up to 1 minute)..."
            for _ in $(seq 100); do running && break; sleep 1; done
            if running; then
                echo "Started outside your desktop session. Progress: ./run_screen.sh status   Live: ./run_screen.sh log"
                exit 0
            fi
            remove_handover
            echo "cron did not start it within 100 s; starting it directly instead (logging out would stop this run)."
        fi
        start_direct
        echo "Started $(basename "$WORK") in tmux session '$SESSION'. Progress: ./run_screen.sh status   Live: ./run_screen.sh log"
        ;;
    cron-start)  # internal: run once by the hand-over cron entry, which it removes first
        remove_handover
        running && exit 0
        start_direct
        echo "[$(date '+%F %T')] started by cron hand-over"
        ;;
    chain)  # internal, run by cron: "chain boot" after every boot, "chain" every 2 minutes
        mode="${2:-periodic}"
        if [ "${CHAIN_DRY_RUN:-0}" = 1 ]; then  # tests: show the decision, start nothing
            echo "running=$(any_running && echo yes || echo no) next=$(next_plan "$mode")"
            exit 0
        fi
        any_running && exit 0
        read -r w s < <(next_plan "$mode") || exit 0
        [ -n "${w:-}" ] || exit 0
        echo "[$(date '+%F %T')] queue ($mode): starting $(basename "$w")"
        SCREEN_WORK="$w" SCREEN_SESSION="$s" "$SELF" start
        ;;
    stop)
        if ! running; then echo "Not running."; exit 0; fi
        pkill -INT -f "$CTRL" || pkill -INT -f "$WORKERS" || true
        for _ in $(seq 240); do pgrep -f "$CTRL" >/dev/null || pgrep -f "$WORKERS" >/dev/null || break; sleep 1; done
        tmux kill-session -t "$SESSION" 2>/dev/null || true
        if pgrep -f "$WORKERS" >/dev/null; then
            echo "WARNING: still running: $(pgrep -af "$WORKERS")"
        else
            echo "Stopped $(basename "$WORK"). Resume with: ./run_screen.sh"
        fi
        ;;
    status)
        for entry in "${QUEUE[@]}"; do
            w=$(realpath -m "${entry%%:*}")
            [ -f "$w/plan.json" ] || continue
            echo "=== $(basename "$w") ($(plan_state "$w"))"
            "$PY" "$DRIVER" --work "$w" status
            echo
        done
        if run=$(active_run); then
            set -- $run
            echo "--- latest epochs of $2"
            grep -a -E " validation ap=" "$1/logs/$2.log" | tail -n 3 | pretty || true
        fi
        ;;
    watch) exec watch -n 10 "$SELF" status ;;
    log)
        echo "Live training output, one line per epoch (about every 3-15 min)."
        echo "Ctrl+C closes this view only; training continues."
        while true; do
            if ! run=$(active_run); then
                if ! pgrep -f "$ANY_CTRL" >/dev/null; then
                    if [ -n "$(next_plan periodic)" ]; then  # between plans: the queue starts the next within 2 min
                        sleep 20
                        continue
                    fi
                    echo "Training is not running. Start it with: ./run_screen.sh"
                    exit 0
                fi
                sleep 5
                continue
            fi
            set -- $run
            file="$1/logs/$2.log"
            # Start at this worker's own start (older restarts are history), showing at most ~25 lines back.
            first=$(grep -a -n "^##### worker started" "$file" 2>/dev/null | tail -n 1 | cut -d: -f1 || true)
            total=$(wc -l <"$file" 2>/dev/null || echo 0)
            from=$(( ${first:-1} > total - 25 ? ${first:-1} : total - 25 ))
            [ "$from" -ge 1 ] || from=1
            echo "=== $2 in $(basename "$1") ($(date '+%H:%M'))"
            tail -n +"$from" -F --pid="$3" "$file" 2>/dev/null | pretty || true
            sleep 2
        done
        ;;
    events) exec tail -n 40 -F "$WORK/logs/controller.log" ;;
    csv) driver csv ;;
    parallel) shift; driver parallel "$@" ;;
    add-seeds)
        shift
        driver add-seeds "$@"
        running && echo "The running controller picks the new jobs up after the current ones." \
                || echo "Start them with: ./run_screen.sh"
        ;;
    autostart)
        tag="molbench-screen-autostart"
        boot="@reboot sleep 120 && '$SELF' chain boot >> '$QUEUE_LOG' 2>&1  # $tag"
        timer="*/2 * * * * '$SELF' chain >> '$QUEUE_LOG' 2>&1  # $tag"
        others() { crontab -l 2>/dev/null | grep -v "$tag" || true; }
        case "${2:-}" in
            on) { others; echo "$boot"; echo "$timer"; } | crontab -
                echo "Auto-start ON: training resumes 2 minutes after every boot, and the next plan starts when one finishes." ;;
            off) others | crontab -; echo "Auto-start OFF." ;;
            *) crontab -l 2>/dev/null | grep -q "$tag" && echo "Auto-start is ON" || echo "Auto-start is OFF" ;;
        esac
        ;;
    *)
        echo "Usage: $0 [start|status|watch|log|events|stop|parallel N|add-seeds --models M.. --seeds S..|csv|autostart on|off]" >&2
        exit 2
        ;;
esac
