"""Controller for the lab PC's GPU: every run gets 6-hour turns, one run on the GPU at a time.

Runs (user's plan, 2026-11-09):
  BoundFormer  B1 (b1_gps) and B4 (b4_ensemble), ogbg-molpcba, seed 101, 100 epochs, fp32
  PairHGT notebook  4 arms x 5 seeds (101, 202, 323, 432, 543), 100 epochs: main arms (GPS_ema, PairHGT) for
                    every seed first, then the ablation arms (A_nogate_notrip, A_gateonly_nobias)
Rotation: the BoundFormer runs whose data is ready plus the first two unfinished notebook runs; each turn goes
to the waiting run that has gone longest without one. BoundFormer pauses itself at the turn's deadline (exact
resume); the notebook stops after the last epoch that fits its time budget.
Before the rotation, once each (marker files): BoundFormer GPU self-test, data preparation (CPU, alone, for its
memory), the GPU probe of each BoundFormer config. B4's conformers build on the CPU during the rotation
(nice 10, preferred victim of the out-of-memory killer: the build resumes where it stopped).

Started by cron through lab_rotation.sh ensure; safe to restart at any point (power cut).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
PY = str(HOME / "miniconda3/envs/thesis/bin/python")
BF_DIR = HOME / "thesis/boundformer"
BF_ROOT = HOME / "thesis/outputs/boundformer/data"
BF_OUT = HOME / "thesis/outputs/boundformer/runs"
PH_CKPT = HOME / "thesis/outputs/pairhgt/checkpoints"
LR = HOME / "thesis/outputs/lab_runs"
LOGS, NBS, MARK = LR / "logs", LR / "notebooks", LR / "markers"
TURN_HOURS = 6.0
BF_SEED = 101
PH_SEEDS = (101, 202, 323, 432, 543)
MAIN, ABLATIONS = ("GPS_ema", "PairHGT"), ("A_nogate_notrip", "A_gateonly_nobias")
NB_SLOTS = 2
NB_TURNS_PER_BF = 4  # user, 2026-11-10: 4 notebook turns, then 1 BoundFormer turn (B1 and B4 alternate)
CONFORMER_WORKERS = 10
BF_WORKERS = 4
MAX_FAILURES = 3
LABEL = {"GPS_ema": "GPS + EMA", "PairHGT": "PairHGT", "A_nogate_notrip": "PairHGT, gate fixed at 1",
         "A_gateonly_nobias": "PairHGT, gate only (no pair bias)", "b1_gps": "BoundFormer B1", "b4_ensemble": "BoundFormer B4",
         "b2_pair": "BoundFormer B2", "b3_single": "BoundFormer B3", "c2_local": "BoundFormer C2", "b5_input": "BoundFormer B5",
         "b6_input_target": "BoundFormer B6"}
# BoundFormer models in priority order (user, 2026-11-10: "whole BoundFormer, all notebook sections" = notebooks 41-47);
# B1 and B4 first (comparison A), B2 needs no conformers so it can fill in while they build.
BF_MODELS = (("b1_gps", "data"), ("b4_ensemble", "conformers"), ("b2_pair", "data"), ("b3_single", "conformers"),
             ("c2_local", "conformers"), ("b5_input", "conformers"), ("b6_input_target", "conformers"))
BF_SLOTS = 2  # BoundFormer runs sharing the BoundFormer turns at a time
BF_SETS = [f"data.root={BF_ROOT}", f"train.out_dir={BF_OUT}", f"train.results_csv={BF_OUT}/results_molpcba.csv"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def marker(name: str) -> Path:
    return MARK / f"{name}.done"


# ------------------------------------------------------------------------------------------------ runs

def plan() -> list[dict]:
    runs = [dict(id=f"boundformer_ogbg-molpcba_{m}_seed{BF_SEED}", kind="bf", model=m, seed=BF_SEED, needs=needs,
                 config=f"configs/molpcba/{m}.yaml", label=f"{LABEL[m]} (seed {BF_SEED})")
            for m, needs in BF_MODELS]
    for arms in (MAIN, ABLATIONS):
        for s in PH_SEEDS:
            for arm in arms:
                runs.append(dict(id=f"pairhgt_{arm}_seed{s}", kind="nb", arm=arm, seed=s,
                                 label=f"PairHGT notebook: {LABEL[arm]}, seed {s}"))
    return runs


def done(run: dict) -> bool:
    if run["kind"] == "bf":
        s = load_json(BF_OUT / "ogbg-molpcba" / run["model"] / f"seed{run['seed']}" / "summary.json", {})
        return bool(s.get("complete"))
    p = load_json(PH_CKPT / f"gps_conf_{run['arm']}_ep100_molpcba" / f"seed{run['seed']}" / "progress.json", {})
    return bool(p.get("finished") and p.get("final"))


def progress(run: dict) -> str:
    if run["kind"] == "bf":
        st = load_json(BF_OUT / "ogbg-molpcba" / run["model"] / f"seed{run['seed']}" / "status.json", {})
        return f"epoch {st.get('epoch', 0)}/{st.get('epochs', 100)}" if st else "not started"
    p = load_json(PH_CKPT / f"gps_conf_{run['arm']}_ep100_molpcba" / f"seed{run['seed']}" / "progress.json", {})
    return f"epoch {p.get('epochs_done', 0)}/{p.get('max_epoch', 100)}" if p else "not started"


# ------------------------------------------------------------------------------------------ processes

def gpu_busy() -> str:
    """Another process holding more than 300 MiB of GPU memory (desktop apps use less)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    busy = []
    for line in out.splitlines():
        try:
            if int(line.split(",")[-1]) > 300:
                busy.append(line.strip())
        except ValueError:
            continue
    return "; ".join(busy)


def running(pattern: str) -> str:
    """pids of a still-running process (e.g. left by a controller that died), excluding this one."""
    out = subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True, text=True).stdout.split()
    return " ".join(p for p in out if int(p) != os.getpid())


def wait_for_gpu() -> None:
    first = True
    while (b := gpu_busy()):
        if first:
            log(f"GPU in use by another process ({b}); waiting")
            first = False
        time.sleep(60)


def background_niceness():
    os.nice(10)
    with open("/proc/self/oom_score_adj", "w") as fh:  # raising it needs no privileges
        fh.write("800")


def run_step(name: str, cmd: list[str], logfile: Path, cwd=BF_DIR, gpu=True, background=False) -> int:
    """A one-off step in the foreground (self-test, preparation, probe). background: nice 10 and the
    out-of-memory killer's first choice, so a RAM shortage stops this step, not VS Code or the training."""
    if gpu:
        wait_for_gpu()
    module = cmd[3] if len(cmd) > 3 and cmd[2] == "-m" else None
    while module and (pids := running(rf"-m {module}( |$)")):
        log(f"{name}: an earlier {module} is still running (pid {pids}); waiting for it")
        time.sleep(120)
    log(f"{name}: {' '.join(cmd[2:])}")
    with open(logfile, "a") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {name} =====\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"),
                            preexec_fn=background_niceness if background else None).returncode
    log(f"{name}: exit {rc}")
    return rc


class Controller:
    def __init__(self):
        for d in (LR, LOGS, NBS, MARK):
            d.mkdir(parents=True, exist_ok=True)
        self.state = load_json(LR / "state.json", {}) or {}
        for k in ("last_end", "turns", "fail", "failed"):
            self.state.setdefault(k, {})
        self.state.setdefault("history", [])
        self.runs = plan()
        self.conf_proc = None
        self.current = None
        self.turn_start = None

    def save(self):
        self.state["history"] = self.state["history"][-300:]
        save_json(LR / "state.json", self.state)

    # ---- CPU lane: conformers for B4
    def conformers(self) -> None:
        if marker("conformers").exists() or not marker("prepare").exists():
            return
        if self.conf_proc is None and not running(r"-m boundformer\.add_conformers") and \
                (LOGS / "boundformer_conformers.log").exists() and self.conformers_complete():
            marker("conformers").touch()
            log("conformer build found complete")
            return
        if self.conf_proc is not None:
            rc = self.conf_proc.poll()
            if rc is None:
                return
            self.conf_proc = None
            if rc == 0:
                marker("conformers").touch()
                log("conformer build finished")
                return
            n = self.state["fail"]["conformers"] = self.state["fail"].get("conformers", 0) + 1
            log(f"conformer build exited with {rc} (failure {n}); it continues where it stopped")
            if n >= 2 * MAX_FAILURES:
                self.state["failed"]["conformers"] = f"exit {rc}"
                self.save()
                return
        if "conformers" in self.state["failed"] or (LR / "STOP").exists():
            return
        if (pids := running(r"-m boundformer\.add_conformers")):
            return  # an earlier build (from a controller that restarted) is still working; never run two
        fh = open(LOGS / "boundformer_conformers.log", "a")
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} conformer build (continues earlier parts) =====\n")
        fh.flush()
        self.conf_proc = subprocess.Popen(
            [PY, "-u", "-m", "boundformer.add_conformers", "--dataset", "ogbg-molpcba", "--root", str(BF_ROOT),
             "--workers", str(CONFORMER_WORKERS)], cwd=BF_DIR, stdout=fh, stderr=subprocess.STDOUT,
            preexec_fn=background_niceness, start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        log(f"conformer build started on the CPU (pid {self.conf_proc.pid}, {CONFORMER_WORKERS} workers)")

    def data_ready(self) -> bool:
        """Ask BoundFormer whether the molpcba data (graphs and pairs) is prepared (READY.json)."""
        code = ("import sys; from boundformer.fingerprint import ready_data_fingerprint as f; "
                f"sys.exit(0 if f({str(BF_ROOT)!r}, 'ogbg-molpcba') else 1)")
        try:
            return subprocess.run([PY, "-c", code], cwd=BF_DIR, capture_output=True, timeout=120).returncode == 0
        except Exception:
            return False

    def conformers_complete(self) -> bool:
        """Ask BoundFormer whether the molpcba conformer build is finished (after a controller restart)."""
        code = ("import sys; from boundformer.fingerprint import ready_info, dataset_dir, ready_conformer_fingerprint as f; "
                f"sys.exit(0 if f(ready_info(dataset_dir({str(BF_ROOT)!r}, 'ogbg-molpcba'))) else 1)")
        try:
            return subprocess.run([PY, "-c", code], cwd=BF_DIR, capture_output=True, timeout=120).returncode == 0
        except Exception:
            return False

    # ---- one-off steps
    def setup(self) -> None:
        chk = LOGS / "boundformer_checks.log"
        if not marker("selftest").exists():
            rc = run_step("BoundFormer GPU self-test", [PY, "-u", "-m", "boundformer.selftest", "--amp", "none",
                          "--out", str(BF_OUT / "checks/selftest.json"), "--skip-if-passed"], chk)
            if rc == 0:
                marker("selftest").touch()
            else:
                self.fail_bf(f"GPU self-test failed (exit {rc})")
        if not marker("prepare").exists() and not self.bf_failed_all():
            while (pids := running(r"-m boundformer\.prepare( |$)")):
                log(f"an earlier data preparation is still running (pid {pids}); waiting for it")
                time.sleep(120)
            if self.data_ready():
                marker("prepare").touch()
                log("BoundFormer data preparation found complete")
                return
            killed = self.state["fail"].get("prepare_killed", 0)  # out-of-memory kills so far: 8, then 4, then 2 workers
            workers = "8" if killed == 0 else "4" if killed == 1 else "2"
            rc = run_step(f"BoundFormer data preparation (CPU, alone, {workers} workers)", [PY, "-u", "-m", "boundformer.prepare",
                          "--dataset", "ogbg-molpcba", "--root", str(BF_ROOT), "--workers", workers],
                          LOGS / "boundformer_prepare.log", gpu=False, background=True)
            if rc == 0:
                marker("prepare").touch()
            else:
                n = self.state["fail"]["prepare"] = self.state["fail"].get("prepare", 0) + 1
                if rc in (-9, 137):
                    self.state["fail"]["prepare_killed"] = self.state["fail"].get("prepare_killed", 0) + 1
                if n >= MAX_FAILURES:
                    self.fail_bf(f"data preparation failed {n} times (exit {rc})")
                self.save()
                log("waiting 5 minutes before the next attempt")
                time.sleep(300)

    def aggregate(self) -> None:
        """BoundFormer's comparison (validation only), once all its runs are finished; the test freeze stays manual."""
        bf = [r for r in self.runs if r["kind"] == "bf"]
        if marker("aggregate").exists() or not all(done(r) or r["id"] in self.state["failed"] for r in bf) \
                or not any(done(r) for r in bf):
            return
        rc = run_step("BoundFormer comparison (validation only)", [PY, "-u", "-m", "boundformer.aggregate", "--runs", str(BF_OUT),
                      "--datasets", "ogbg-molpcba", "--seeds", str(BF_SEED), "--min-seeds", "1",
                      "--json", str(BF_OUT / "decision_molpcba_seed101.json")], LOGS / "boundformer_checks.log", gpu=False,
                      background=True)
        if rc == 0:
            marker("aggregate").touch()

    def probe(self, run: dict) -> bool:
        name = f"probe_{run['model']}"
        if marker(name).exists():
            return True
        rc = run_step(f"BoundFormer probe {run['model']}", [PY, "-u", "-m", "boundformer.probe", "--config", run["config"],
                      "--seeds", str(run["seed"]), "--out", str(BF_OUT / f"checks/probe/molpcba_{run['model']}.json"),
                      "--skip-if-passed", str(BF_OUT / "checks/probe"), "--set", *BF_SETS], LOGS / "boundformer_checks.log")
        if rc == 0:
            marker(name).touch()
            return True
        self.state["failed"][run["id"]] = f"probe failed (exit {rc}); see boundformer_checks.log"
        self.save()
        return False

    def fail_bf(self, why: str) -> None:
        for r in self.runs:
            if r["kind"] == "bf":
                self.state["failed"].setdefault(r["id"], why)
        log(f"BoundFormer runs set aside: {why}")
        self.save()

    def bf_failed_all(self) -> bool:
        return all(r["id"] in self.state["failed"] for r in self.runs if r["kind"] == "bf")

    # ---- rotation
    def ready(self, run: dict) -> bool:
        if run["kind"] == "nb":
            return True
        return marker("prepare").exists() and (run["needs"] == "data" or marker("conformers").exists())

    def active(self) -> list[dict]:
        open_runs = [r for r in self.runs if r["id"] not in self.state["failed"] and not done(r)]
        bf = [r for r in open_runs if r["kind"] == "bf" and self.ready(r)][:BF_SLOTS]
        nb = [r for r in open_runs if r["kind"] == "nb"][:NB_SLOTS]
        return bf + nb

    def pick(self, act: list[dict]) -> dict:
        """4 notebook turns, then 1 BoundFormer turn; within each kind the run waiting longest goes next."""
        order = {r["id"]: i for i, r in enumerate(self.runs)}
        oldest = lambda r: (self.state["last_end"].get(r["id"], 0), order[r["id"]])
        bf = [r for r in act if r["kind"] == "bf"]
        nb = [r for r in act if r["kind"] == "nb"]
        if bf and (not nb or self.state.get("nb_since_bf", 0) >= NB_TURNS_PER_BF):
            return min(bf, key=oldest)
        return min(nb or bf, key=oldest)

    def command(self, run: dict, deadline: float) -> tuple[list[str], Path]:
        logfile = LOGS / f"{run['id']}.log"
        if run["kind"] == "bf":
            return ([PY, "-u", "-m", "boundformer.train", "--config", run["config"], "--seed", str(run["seed"]),
                     "--set", *BF_SETS, f"data.num_workers={BF_WORKERS}", f"train.deadline_unix={deadline:.0f}"], logfile)
        minutes = int((deadline - time.time()) / 60)
        out_nb = NBS / f"{run['id']}_{time.strftime('%Y%m%d-%H%M')}.ipynb"
        return ([PY, "-u", str(HOME / "thesis/labrun/pairhgt_turn.py"), "--arm", run["arm"], "--seed", str(run["seed"]),
                 "--minutes", str(minutes), "--log", str(logfile), "--out-nb", str(out_nb)], logfile)

    def turn(self, run: dict) -> None:
        if run["kind"] == "bf" and not self.probe(run):
            return
        wait_for_gpu()
        start = time.time()
        deadline = start + TURN_HOURS * 3600
        cmd, logfile = self.command(run, deadline)
        self.current, self.turn_start = run, start
        n = self.state["turns"][run["id"]] = self.state["turns"].get(run["id"], 0) + 1
        log(f"turn {n} of {run['label']} ({progress(run)}) until about {time.strftime('%H:%M', time.localtime(deadline))}")
        self.write_queue()
        if run["kind"] == "bf":
            fh = open(logfile, "a")
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} turn {n} (6-hour slot) =====\n")
            fh.flush()
            out = fh
        else:
            out = open(LR / "rotation.log", "a")  # the notebook runner writes the run's log itself
        proc = subprocess.Popen(cmd, cwd=BF_DIR if run["kind"] == "bf" else HOME / "thesis/labrun", stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, PYTHONUNBUFFERED="1"))
        last_queue = 0.0
        while (rc := proc.poll()) is None:
            time.sleep(30)
            self.conformers()
            if (LR / "STOP_NOW").exists() or time.time() > deadline + 45 * 60:
                why = "stop-now requested" if (LR / "STOP_NOW").exists() else "turn overran its slot by 45 min"
                log(f"stopping {run['label']}: {why}")
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
                break
            if time.time() - last_queue > 300:
                self.write_queue()
                last_queue = time.time()
        out.close()
        end = time.time()
        self.state["last_end"][run["id"]] = end
        self.state["nb_since_bf"] = self.state.get("nb_since_bf", 0) + 1 if run["kind"] == "nb" else 0
        self.state["history"].append(dict(id=run["id"], start=start, end=end, exit=rc))
        finished = done(run)
        ok = rc == 0 or (run["kind"] == "bf" and rc == 3)
        if ok or finished:
            self.state["fail"].pop(run["id"], None)
        elif rc in (2, -9, 137) or (run["kind"] == "bf" and rc < 0):
            # killed (notebook kernel died, or out of memory): not the run's fault; it resumes from its last
            # checkpoint at its next turn and is never set aside for this. Short pause so memory can settle.
            self.state["oom_kills"] = self.state.get("oom_kills", 0) + 1
            log(f"{run['label']} was killed (exit {rc}, probably out of memory); it resumes at its next turn")
            time.sleep(300)
        else:
            k = self.state["fail"][run["id"]] = self.state["fail"].get(run["id"], 0) + 1
            if (run["kind"] == "bf" and rc in (4, 5)) or k >= MAX_FAILURES:
                self.state["failed"][run["id"]] = f"exit {rc} after {k} failure(s); see logs/{run['id']}.log"
        log(f"{run['label']}: turn ended after {(end - start) / 3600:.2f} h, exit {rc}, {progress(run)}"
            + (" — FINISHED" if finished else ""))
        self.current = None
        self.save()
        self.write_queue()

    # ---- what the progress page shows
    def write_queue(self) -> None:
        L = []
        if self.current:
            L.append(f"Now on the GPU: {self.current['label']} ({progress(self.current)}), turn started "
                     f"{time.strftime('%H:%M', time.localtime(self.turn_start))}, ends by about "
                     f"{time.strftime('%H:%M', time.localtime(self.turn_start + TURN_HOURS * 3600))}")
        act = self.active()
        if act:
            L.append("Taking 6-hour turns: " + " · ".join(f"{r['label']} ({progress(r)})" for r in act))
            k = self.state.get("nb_since_bf", 0)
            L.append(f"Turn pattern: {NB_TURNS_PER_BF} PairHGT-notebook turns, then 1 BoundFormer turn "
                     f"(notebook turns since the last BoundFormer turn: {k})")
        waiting = [r for r in self.runs if r["kind"] == "bf" and r["id"] not in self.state["failed"]
                   and not done(r) and not self.ready(r)]
        for r in waiting:
            need = "data preparation" if not marker("prepare").exists() else "its conformers (CPU build running)"
            L.append(f"Waiting: {r['label']}, needs {need}")
        queued_bf = [r for r in self.runs if r["kind"] == "bf" and r not in act and r not in waiting and not done(r)
                     and r["id"] not in self.state["failed"]]
        if queued_bf:
            L.append("BoundFormer later (2 at a time share its turns): " + ", ".join(r["label"] for r in queued_bf))
        later = [r for r in self.runs if r["kind"] == "nb" and r not in act and not done(r) and r["id"] not in self.state["failed"]]
        if later:
            L.append(f"Later ({len(later)} notebook runs): " + ", ".join(r["label"].replace("PairHGT notebook: ", "") for r in later[:6])
                     + (" …" if len(later) > 6 else ""))
        fin = [r for r in self.runs if done(r)]
        if fin:
            L.append(f"Finished ({len(fin)}/{len(self.runs)}): " + ", ".join(r["label"] for r in fin))
        for rid, why in self.state["failed"].items():
            lab = next((r["label"] for r in self.runs if r["id"] == rid), rid)
            L.append(f"Set aside: {lab}: {why}")
        if marker("prepare").exists() and not marker("conformers").exists():
            tail = ""
            try:
                lines = [l for l in (LOGS / "boundformer_conformers.log").read_text(errors="replace").splitlines() if l.strip()]
                tail = lines[-1][:160] if lines else ""
            except OSError:
                pass
            L.append(f"CPU: conformer build for B4 {'running' if self.conf_proc else 'not running'}" + (f" — {tail}" if tail else ""))
        if (LR / "STOP").exists():
            L.append("STOP requested: the controller stops after the current turn.")
        (LR / "queue.txt").write_text("\n".join(L) + "\n")

    def main(self) -> int:
        log(f"controller started (pid {os.getpid()})")
        if not marker("measure").exists():
            log("speed measurement (PairHGT notebook debug step) not done yet")
            wait_for_gpu()
            rc = subprocess.run([PY, "-u", str(HOME / "thesis/labrun/pairhgt_turn.py"), "--arm", "PairHGT", "--seed", "101",
                                 "--minutes", "60", "--debug", "--log", str(LOGS / "measure_pairhgt_debug.log"),
                                 "--out-nb", str(NBS / "measure_PairHGT_debug.ipynb")]).returncode
            if rc == 0:
                marker("measure").touch()
            else:
                log(f"debug step failed (exit {rc}); continuing, see logs/measure_pairhgt_debug.log")
        self.setup()
        while True:
            if (LR / "STOP").exists():
                log("STOP requested; controller exits (conformer build stopped too, it resumes later)")
                if self.conf_proc and self.conf_proc.poll() is None:
                    os.killpg(self.conf_proc.pid, signal.SIGTERM)
                (LR / "STOP_NOW").unlink(missing_ok=True)
                self.write_queue()
                return 0
            self.setup()  # retries a failed preparation
            self.conformers()
            self.aggregate()
            act = self.active()
            if not act:
                if self.conf_proc and self.conf_proc.poll() is None:
                    time.sleep(60)
                    continue
                if any(not done(r) and r["id"] not in self.state["failed"] for r in self.runs):
                    log("nothing ready to run; waiting")
                    self.write_queue()
                    time.sleep(300)
                    continue
                marker("all").touch()
                self.write_queue()
                log("all runs finished or set aside; controller exits")
                return 0
            self.turn(self.pick(act))


if __name__ == "__main__":
    sys.exit(Controller().main())
