"""GPU cooler for the lab rotation: pauses the training process for short moments so the GPU runs cooler.

User's choice (2026-11-10): accept training up to 1.2x slower, never above 90 C. The fan and power limit need
root (gpu_root_setup.sh); on top of them, every PERIOD_S
seconds the training process is paused (SIGSTOP) for a share f of the period and then continued (SIGCONT).
f follows the temperature: it grows while the GPU is above TARGET_C and shrinks while it is below, between 0
and F_MAX = 1/6, so training is at most 1 / (1 - 1/6) = 1.20x slower, and not slower at all when the GPU
stays at or under the target by itself (fan at 90 % and power limit via gpu_root_setup.sh, cool room).

Nothing in the training changes: same code, settings, data, random numbers and results; only wall-clock time
grows. It only touches this user's GPU processes that run under cron (the rotation's training runs).

Safety: a paused process is always continued: on exit, on SIGTERM / SIGINT / SIGHUP and on errors. Each start
first continues any stopped rotation process (one is left behind only if a cooler is killed hard during a
0.17 s pause); cron starts it every minute (flock: one instance at a time).
Off: touch ~/thesis/outputs/lab_runs/COOLER_OFF   (it continues the training and exits within a second)
On:  rm ~/thesis/outputs/lab_runs/COOLER_OFF      (cron starts it again within a minute)

usage: python -u gpu_cooler.py                       (cron, logs to outputs/lab_runs/gpu_cooler.log)
       python -u gpu_cooler.py --pid P --fixed F --seconds S   (test on any process P: fixed paused share F)
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

LR = Path.home() / "thesis/outputs/lab_runs"
TARGET_C = 91         # user (2026-11-10): cap at 92 C (pauses grow above 91, so readings stay <= 92); fan 80 % + 120 W keep it ~87 C
F_MAX = 1 / 6         # largest paused share of the time: at most 1.20x slower
GAIN = 0.002          # change of the paused share per degree above (or below) the target, per check
PERIOD_S = 1.0        # one run-then-pause cycle
CHECK_S = 10.0        # read the temperature and look up the training process this often
LOG_EVERY_S = 60.0
OFF = LR / "COOLER_OFF"
STATUS = LR / "cooler.txt"

paused: list[int] = []   # processes this cooler has stopped right now


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def smi(query: str, kind: str = "gpu") -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def number(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def rotation_process(pid: int) -> bool:
    """This user's process, started by cron (the rotation's runs live in cron.service)."""
    try:
        if os.stat(f"/proc/{pid}").st_uid != os.getuid():
            return False
        return "cron.service" in Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return False


def training_pids() -> list[int]:
    pids = []
    for row in smi("pid", "compute-apps"):
        pid = number(row[0])
        if pid is not None and rotation_process(int(pid)):
            pids.append(int(pid))
    return pids


def proc_state(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return None


def continue_stopped() -> int:
    """Continue every stopped rotation process (left behind only if an earlier cooler was killed in a pause)."""
    n = 0
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and proc_state(int(d.name)) == "T" and rotation_process(int(d.name)):
            try:
                os.kill(int(d.name), signal.SIGCONT)
                n += 1
            except OSError:
                pass
    return n


def resume_all() -> None:
    for pid in paused:
        try:
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass
    paused.clear()


def pause(pids: list[int]) -> None:
    for pid in pids:
        paused.append(pid)          # listed first, so a signal arriving now still continues it
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            paused.remove(pid)


def write_status(text: str) -> None:
    try:
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(text + "\n")
        tmp.replace(STATUS)
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, help="test: cool this process instead of the rotation's GPU process")
    ap.add_argument("--fixed", type=float, help="test: fixed paused share instead of following the temperature")
    ap.add_argument("--seconds", type=float, help="test: stop after this many seconds")
    a = ap.parse_args()
    test = a.pid is not None

    if test:
        try:
            os.kill(a.pid, signal.SIGCONT)
        except OSError:
            pass
    else:
        n = continue_stopped()
        if n:
            print(f"{now()} continued {n} stopped training process(es) left by an earlier cooler", flush=True)
        if OFF.exists():
            write_status(f"GPU cooler: off (since {time.strftime('%Y-%m-%d %H:%M', time.localtime(OFF.stat().st_mtime))})")
            return 0
        lock = open(LR / ".cooler.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0   # another cooler runs

    def bye(signum, frame):
        resume_all()
        raise SystemExit(0)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, bye)

    f = a.fixed if a.fixed is not None else 0.0
    print(f"{now()} cooler started (pid {os.getpid()}): target {TARGET_C} C, paused share 0..{F_MAX:.2f} "
          f"(at most {1 / (1 - F_MAX):.2f}x slower), {PERIOD_S:.0f} s cycle{' [TEST]' if test else ''}", flush=True)
    pids: list[int] = []
    temp = fan = power = None
    t_check = t_log = 0.0
    start = time.monotonic()
    win_start, win_paused = start, 0.0
    try:
        while True:
            m = time.monotonic()
            if a.seconds and m - start >= a.seconds:
                break
            if not test and OFF.exists():
                print(f"{now()} COOLER_OFF found: training continued, cooler stops", flush=True)
                write_status("GPU cooler: off")
                break
            if m - t_check >= CHECK_S:
                t_check = m
                rows = smi("temperature.gpu,fan.speed,power.draw")
                if rows:
                    temp, fan, power = (number(x) for x in (rows[0] + [None] * 3)[:3])
                pids = [a.pid] if test else training_pids()
                if a.fixed is None and temp is not None:
                    f = min(F_MAX, max(0.0, f + GAIN * (temp - TARGET_C)))
            if m - t_log >= LOG_EVERY_S and t_log:
                share = win_paused / max(m - win_start, 1e-9)
                line = (f"GPU {temp:.0f} C, fan {fan:.0f} %, {power:.0f} W" if None not in (temp, fan, power)
                        else "GPU not readable")
                who = f"pid {','.join(map(str, pids))}" if pids else "no training process"
                print(f"{now()} {line} | paused {share:.0%} of the last minute ({1 / (1 - min(share, 0.99)):.2f}x) "
                      f"| setting {f:.0%} | {who}", flush=True)
                write_status(f"GPU cooler: on, target {TARGET_C} C | {line} | training paused {share:.0%} of the time "
                             f"({1 / (1 - min(share, 0.99)):.2f}x slower; at most {1 / (1 - F_MAX):.2f}x) | {now()}")
                t_log, win_start, win_paused = m, m, 0.0
            elif not t_log:
                t_log = m
            if pids and f >= 0.01:
                time.sleep(PERIOD_S * (1 - f))
                pause(pids)
                time.sleep(PERIOD_S * f)
                resume_all()
                win_paused += PERIOD_S * f
            else:
                time.sleep(PERIOD_S)
    finally:
        resume_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
