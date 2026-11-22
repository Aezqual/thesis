"""Build the lab-progress pages: an overview, one page per model (epoch table + curve), molbench results.

Reads only the files the trainers already write (nothing is changed there):
  BoundFormer   <bf-runs>/<dataset>/<model>/seed<k>/{status,history,test_peeks}.json
  PairHGT       <pairhgt>/<run tag>/seed<k>/progress.json
  molbench      outputs/screen_pcba and outputs/pcba_200ep screen_results.csv
  logs          <logs>/*.log (last lines shown on the model's page when the file name contains its id)

usage: python -I lab_progress.py --out REPO_DIR [--bf-runs DIR] [--pairhgt DIR] [--logs DIR] [--molbench CSV ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

HOME = Path.home()
DEFAULTS = dict(
    bf_runs=HOME / "thesis/outputs/boundformer/runs",
    pairhgt=HOME / "thesis/outputs/pairhgt/checkpoints",
    pairhgt_outputs=HOME / "thesis/outputs/pairhgt/outputs",
    logs=HOME / "thesis/outputs/lab_runs/logs",
    queue=HOME / "thesis/outputs/lab_runs/queue.txt",
    molbench=[("100-epoch screen (seed 28)", HOME / "thesis/outputs/screen_pcba/screen_results.csv"),
              ("200-epoch round (seed 28, long200 recipe)", HOME / "thesis/outputs/pcba_200ep/screen_results.csv")],
)
STALE_MINUTES = 30
LOG_LINES = 80
PROC_PATTERN = (r"boundformer\.(train|jobs|prepare|add_conformers|probe|selftest|aggregate|freeze)|"
                r"ipykernel_launcher|run_notebook|lab_rotation|screen_pcba[.]py")


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def fmt_ap(x):
    return "–" if num(x) is None else f"{x:.4f}"


def fmt_hours(seconds, state=None):
    if state == "finished":
        return "done"
    if seconds is None:
        return "–"
    h = seconds / 3600
    return f"{h * 60:.0f} min" if h < 1 else f"{h:.1f} h"


def ago(unix):
    if not unix:
        return "–"
    m = (time.time() - unix) / 60
    return f"{m:.0f} min ago" if m < 90 else f"{m / 60:.1f} h ago"


def local(unix):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(unix))


# ----------------------------------------------------------------------------------------------- runs

def boundformer_runs(root: Path) -> list[dict]:
    runs = []
    for st_path in sorted(root.glob("*/*/seed*/status.json")):
        d = st_path.parent
        st = load_json(st_path) or {}
        hist = (load_json(d / "history.json") or {}).get("history", [])
        peeks = (load_json(d / "test_peeks.json") or {}).get("peeks", [])
        model, dataset = d.parent.name, d.parent.parent.name
        seed = st.get("seed", d.name.replace("seed", ""))
        rows = []
        best, best_ep = -1.0, None
        for r in hist:
            v = num(r.get("val"))
            if v is not None and v > best:
                best, best_ep = v, r["epoch"]
            rows.append(dict(epoch=r["epoch"] + 1, train_loss=num(r.get("train_loss")), val=v,
                             other=num(r.get("val_raw")), best=best if best >= 0 else None,
                             best_epoch=None if best_ep is None else best_ep + 1, lr=num(r.get("lr")),
                             seconds=(r.get("epoch_seconds") or 0) + (r.get("eval_seconds") or 0),
                             test=num(r.get("test_peek")), mem=r.get("peak_mem_gb")))
        epochs = int(st.get("epochs") or 0)
        done = len(rows)
        per_epoch = sum(r["seconds"] for r in rows[-5:]) / len(rows[-5:]) if rows else None
        state = st.get("state", "?")
        if state == "complete" or (epochs and done >= epochs):
            state = "finished"
        sbe = st.get("best_epoch")
        summary = load_json(d / "summary.json") or {}
        info = load_json(d / "run.json") or {}
        try:
            import yaml
            cfg = yaml.safe_load((d / "config.yaml").read_text()) or {}
        except Exception:
            cfg = {}
        t, m, dd = cfg.get("train", {}), cfg.get("model", {}), cfg.get("data", {})
        settings = [
            ("Epochs (warm-up)", f"{t.get('epochs')} ({t.get('warmup_epochs')})"),
            ("Batch size", dd.get("max_graphs_per_batch")),
            ("Learning rate, weight decay", f"{t.get('lr')}, {t.get('weight_decay')}"),
            ("Layers × width, heads", f"{m.get('num_layers')} × {m.get('hidden_dim')}, {m.get('num_heads')}"),
            ("Dropout, attention dropout", f"{m.get('dropout')}, {m.get('attn_dropout')}"),
            ("Pair width, triplets", f"{m.get('pair_width')}, {m.get('triplets', '–')}" if m.get("pair_width") else "no pair channel"),
            ("Distance head (conformer target)", m.get("geo_head", "none")),
            ("Conformer input", m.get("conf_input", False)),
            ("Precision", "fp32" if t.get("amp") == "none" else t.get("amp")),
            ("TF32", t.get("allow_tf32")),
            ("EMA half-life (epochs)", t.get("ema_half_life_epochs")),
            ("Schedule, gradient clip", f"{t.get('schedule')}, {t.get('grad_clip')}"),
        ] if cfg else []
        hist_all = load_json(d / "history.json") or {}
        last_peek = peeks[-1] if peeks else None
        runs.append(dict(
            params=summary.get("params"), settings=settings, started=info.get("created_unix"),
            sessions=len(hist_all.get("sessions") or []) or None,
            peak_mem=max([r["mem"] for r in rows if r.get("mem")] or [None]) if any(r.get("mem") for r in rows) else summary.get("peak_mem_gb"),
            test_cell=("–" if not last_peek else
                       f"{last_peek['test']:.4f} (at best epoch {last_peek['best_epoch'] + 1})" if state == "finished" else
                       f"{last_peek['test']:.4f} (peek, best ep {last_peek['best_epoch'] + 1})"),
            id=f"boundformer_{dataset}_{model}_seed{seed}", code="BoundFormer", model=model, dataset=dataset,
            seed=seed, state=state, message=st.get("message", ""), done=done, epochs=epochs, rows=rows,
            best=num(st.get("best_val")), best_epoch=sbe + 1 if isinstance(sbe, int) and sbe >= 0 else None,
            weights=st.get("weights", "raw"), other_name="raw weights" if st.get("weights") == "ema" else None,
            left=per_epoch * (epochs - done) if per_epoch and epochs else None, updated=st.get("updated_unix"),
            test_note="Test peeks: the test score of the best-validation weights so far, every 5 epochs. "
                      "Recorded only; validation decides everything.",
            peeks=[(p["epoch"] + 1, p["best_epoch"] + 1, p["best_val"], p["test"]) for p in peeks], final=None))
    return runs


def pairhgt_runs(root: Path) -> list[dict]:
    runs = []
    for p in sorted(root.glob("*/seed*/progress.json")):
        pr = load_json(p) or {}
        h = pr.get("history") or {}
        val, ema = h.get("val_ap") or [], h.get("ema_val_ap") or []
        rows, best, best_ep = [], -1.0, None
        for i, v in enumerate(val):
            v = num(v)
            if v is not None and v > best:
                best, best_ep = v, i + 1
            get = lambda k: num((h.get(k) or [None] * (i + 1))[i]) if i < len(h.get(k) or []) else None
            rows.append(dict(epoch=i + 1, train_loss=get("train_loss"), val=v, other=get("ema_val_ap"),
                             best=best if best >= 0 else None, best_epoch=best_ep, lr=get("lr"),
                             seconds=get("seconds") or 0, test=None, mem=None, temp=get("max_temp_c")))
        epochs, done = int(pr.get("max_epoch") or 0), len(rows)
        per_epoch = sum(r["seconds"] for r in rows[-5:]) / len(rows[-5:]) if rows else None
        b, be = pr.get("best") or {}, pr.get("best_ema") or {}
        try:
            upd = time.mktime(time.strptime(pr.get("updated", ""), "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            upd = p.stat().st_mtime
        arm = pr.get("arm", p.parent.parent.name)
        fin = pr.get("final")
        ident = pr.get("identity") or {}
        settings = [
            ("Epochs (warm-up)", f"{ident.get('max_epoch')} ({ident.get('warmup_epochs')})"),
            ("Batch size", ident.get("batch_size")),
            ("Learning rate, weight decay", f"{ident.get('base_lr')}, {ident.get('weight_decay')}"),
            ("Layers × width, heads", f"{ident.get('layers')} × {ident.get('dim_hidden')}, {ident.get('n_heads')}"),
            ("Dropout, attention dropout", f"{ident.get('dropout')}, {ident.get('attn_dropout')}"),
            ("Pair channel", f"width {ident.get('pair_dim')}, dropout {ident.get('pair_dropout')}, value gate {ident.get('value_gate')}"
             if ident.get("pair_channel") else "no pair channel"),
            ("Precision", "fp32 (TF32 matrix products)"),
            ("EMA decay", ident.get("ema_decay")),
            ("Gradient clip", ident.get("clip_grad_norm")),
            ("Protocol", ident.get("protocol")),
            ("Notebook version, config hash", f"{pr.get('notebook_version')}, {pr.get('config_hash')}"),
        ] if ident else []
        temps = [r["temp"] for r in rows if r.get("temp") not in (None, -1)]
        if fin:
            test_cell = " / ".join(f"{k} {fin[k]['test_ap']:.4f}" for k in ("raw", "ema") if k in fin) + " (final)"
        else:
            test_cell = "after training"
        runs.append(dict(
            params=pr.get("params"), settings=settings, started=None,
            sessions=1 + len(pr.get("resumes") or []) if rows else None, peak_mem=None,
            max_temp=max(temps) if temps else None, test_cell=test_cell,
            id=f"pairhgt_{arm}_seed{pr.get('seed')}", code="PairHGT notebook", arm=arm, source=p, model=pr.get("report_name", arm),
            dataset="ogbg-molpcba", seed=pr.get("seed"), state=pr.get("status", "?"), message="", done=done,
            epochs=epochs, rows=rows, best=num(b.get("val_ap")), best_epoch=(b.get("epoch", -1) + 1) or None,
            weights="raw", other_name="EMA weights", ema_best=num(be.get("val_ap")),
            ema_best_epoch=(be.get("epoch", -1) + 1) or None,
            left=per_epoch * (epochs - done) if per_epoch and epochs else None, updated=upd,
            test_note="Protocol 'test once': the test split is evaluated only after training, once per weight type.",
            peeks=[], final=fin))
    return runs


# --------------------------------------------------------------------------------------------- system

def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def system_info() -> dict:
    info = {}
    q = sh(["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits"])
    if q:
        name, temp, util, used, total, power = [x.strip() for x in q.splitlines()[0].split(",")]
        info["gpu"] = f"{name}: {temp} °C, {util}% busy, memory {int(used) / 1024:.1f} of {int(total) / 1024:.0f} GB, {power} W"
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        mem[k] = int(v.split()[0]) / 2**20
    info["ram"] = f"{mem['MemAvailable']:.1f} of {mem['MemTotal']:.0f} GB free"
    du = shutil.disk_usage(HOME)
    info["disk"] = f"{du.free / 2**30:.0f} GB free"
    up = float(Path("/proc/uptime").read_text().split()[0])
    info["uptime"] = f"on since {local(time.time() - up)} ({up / 3600:.0f} h)"
    procs = []
    for line in sh(["pgrep", "-af", PROC_PATTERN]).splitlines():
        pid, _, cmd = line.partition(" ")
        if "lab_progress" in cmd or "pgrep" in cmd:
            continue
        m = re.search(r"--config\s+\S*?/?([\w.-]+)\.yaml", cmd)
        label = m.group(1) if m else cmd.split()[-1] if "ipykernel" not in cmd else "notebook kernel"
        if "boundformer." in cmd:
            label = re.search(r"boundformer\.(\w+)", cmd).group(1) + (f" {label}" if m else "")
        procs.append(label)
    info["procs"] = procs
    return info


# -------------------------------------------------------------------------------------------- writing

def chart(run: dict, path: Path) -> bool:
    rows = [r for r in run["rows"] if r["val"] is not None]
    if not rows:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2), dpi=90)
    lab = "validation AP (EMA weights)" if run["weights"] == "ema" else "validation AP"
    a1.plot(ep, [r["val"] for r in rows], color="#1f6feb", lw=1.6, label=lab)
    other = [(r["epoch"], r["other"]) for r in rows if r["other"] is not None]
    if other and run.get("other_name"):
        a1.plot(*zip(*other), color="#d29922", lw=1.0, alpha=0.8, label=f"validation AP ({run['other_name']})")
    if run["best_epoch"]:
        a1.axvline(run["best_epoch"], color="#888", ls=":", lw=1)
        a1.scatter([run["best_epoch"]], [run["best"]], color="#cf222e", zorder=3, s=18,
                   label=f"best {run['best']:.4f} @ epoch {run['best_epoch']}")
    a1.set_xlabel("epoch"); a1.set_title("Validation AP"); a1.grid(alpha=0.3); a1.legend(fontsize=7, loc="lower right")
    if run["epochs"]:
        a1.set_xlim(0, run["epochs"] + 1); a2.set_xlim(0, run["epochs"] + 1)
    tl = [(r["epoch"], r["train_loss"]) for r in run["rows"] if r["train_loss"] is not None]
    if tl:
        a2.plot(*zip(*tl), color="#2da44e", lw=1.4)
    a2.set_xlabel("epoch"); a2.set_title("Training loss"); a2.grid(alpha=0.3)
    fig.suptitle(f"{run['model']} (seed {run['seed']}), {run['done']}/{run['epochs']} epochs", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return True


def log_tail(run: dict, logs: Path) -> list[str]:
    if not logs.is_dir():
        return []
    cands = [p for p in logs.glob("*.log") if p.stem == run["id"] or p.stem.startswith(run["id"] + "_")]
    if not cands:
        return []
    path = max(cands, key=lambda p: p.stat().st_mtime)
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 400_000))
        text = fh.read().decode("utf-8", "replace").replace("\r", "\n")
    lines = [l for l in text.splitlines() if l.strip() and not re.search(r"\d+it/s\]|s/it\]|\|\s*\d+/\d+ \[", l)]
    return lines[-LOG_LINES:]


def minutes_per_epoch(run: dict) -> str:
    last = run["rows"][-5:]
    return f"{sum(r['seconds'] for r in last) / len(last) / 60:.1f}" if last else "–"


def params_from_log(run: dict, logs: Path):
    """Parameter count from the trainer's start line ("params 9,744,496") when no summary has it yet."""
    found = None
    for line in log_tail(run, logs) if logs.is_dir() else []:
        m = re.search(r"params ([\d,]+)", line)
        if m:
            found = int(m.group(1).replace(",", ""))
    return found


def model_page(run: dict, out: Path, logs: Path) -> None:
    has_chart = chart(run, out / "models" / f"{run['id']}.png")
    L = [f"# {run['model']} — seed {run['seed']}", "",
         f"[← all models](../README.md) · {run['code']} · {run['dataset']}", "",
         "| | |", "|---|---|",
         f"| State | **{run['state']}**{(' (' + run['message'] + ')') if run['message'] else ''} |",
         f"| Epochs | {run['done']} of {run['epochs']} |",
         f"| Best validation AP | **{fmt_ap(run['best'])}**" + (f" at epoch {run['best_epoch']}" if run['best_epoch'] else "") +
         (" (EMA weights, the reported ones)" if run['weights'] == 'ema' else "") + " |"]
    if run.get("ema_best") is not None:
        L.append(f"| Best validation AP, EMA weights | {fmt_ap(run['ema_best'])} at epoch {run['ema_best_epoch']} |")
    params = run.get("params") or params_from_log(run, logs)
    L += [f"| Test AP | {run.get('test_cell', '–')} |",
          f"| Seed | {run['seed']} |",
          f"| Parameters | {f'{params:,}' if params else '–'} |",
          f"| Minutes per epoch (last 5, incl. validation) | {minutes_per_epoch(run)} |",
          f"| Training time so far | {fmt_hours(sum(r['seconds'] for r in run['rows'])) if run['rows'] else '–'} |",
          f"| Training time left | {fmt_hours(run['left'], run['state'])} |"]
    if run.get("started"):
        L.append(f"| Started | {local(run['started'])} |")
    if run.get("sessions"):
        L.append(f"| Sessions (start + resumes) | {run['sessions']} |")
    if run.get("peak_mem"):
        L.append(f"| Peak GPU memory | {run['peak_mem']:.1f} GB |")
    if run.get("max_temp"):
        L.append(f"| Hottest GPU reading | {run['max_temp']} °C |")
    L += [f"| Last update | {local(run['updated']) if run['updated'] else '–'} ({ago(run['updated'])}) |", ""]
    if has_chart:
        L += [f"![curves]({run['id']}.png)", ""]
    if run.get("settings"):
        L += ["<details><summary>Settings of this run</summary>", "", "| Setting | Value |", "|---|---|",
              *[f"| {k} | {v} |" for k, v in run["settings"]], "", "</details>", ""]
    if run["final"]:
        f = run["final"]
        L += ["## Final test (evaluated once)", "", "| Weights | Epoch | Validation AP | Test AP |", "|---|---|---|---|"]
        for k in ("raw", "ema"):
            if k in f:
                L.append(f"| {k} | {f[k]['epoch_1based']} | {f[k]['val_ap']:.4f} | {f[k]['test_ap']:.4f} |")
        L.append("")
    if run["peeks"]:
        L += ["## Test peeks", "", run["test_note"], "", "| After epoch | Best epoch so far | Best validation AP | Test AP |",
              "|---|---|---|---|"]
        L += [f"| {e} | {be} | {bv:.4f} | {t:.4f} |" for e, be, bv, t in reversed(run["peeks"])]
        L.append("")
    elif not run["final"]:
        L += [f"_{run['test_note']}_", ""]
    other = run.get("other_name")
    L += ["## Every epoch (newest first)", "",
          "| Epoch | Train loss | Val AP" + (f" | Val AP ({other})" if other else "") + " | Best so far | LR | Minutes |",
          "|---|---|---|" + ("---|" if other else "") + "---|---|---|"]
    for r in reversed(run["rows"]):
        mark = " ⭐" if r["epoch"] == r["best_epoch"] else ""
        loss = "–" if r["train_loss"] is None else f"{r['train_loss']:.4f}"
        lr = "–" if r["lr"] is None else f"{r['lr']:.2e}"
        cols = [str(r["epoch"]), loss, fmt_ap(r["val"]) + mark] + ([fmt_ap(r["other"])] if other else []) + \
               [f"{fmt_ap(r['best'])} (ep {r['best_epoch']})", lr, f"{r['seconds'] / 60:.1f}"]
        L.append("| " + " | ".join(cols) + " |")
    tail = log_tail(run, logs)
    if tail:
        L += ["", f"## Last {len(tail)} log lines", "", "_The log counts epochs from 0; the tables above count from 1._", "", "```", *tail, "```"]
    (out / "models" / f"{run['id']}.md").write_text("\n".join(L) + "\n")


def molbench_page(out: Path, sources) -> bool:
    L = ["# molbench results (finished)", "", "[← all models](README.md)", "",
         "Best epoch picked by validation AP; test AP computed once from that checkpoint. "
         "Tables with different budgets or settings are kept separate.", ""]
    any_rows = False
    for title, path in sources:
        try:
            rows = list(csv.DictReader(open(path)))
        except OSError:
            continue
        any_rows = True
        rows.sort(key=lambda r: -float(r.get("valid_ap") or 0))
        L += [f"## {title}", "", "| Model | Seed | Epochs | Best epoch | Validation AP | Test AP | Parameters | "
              "Min/epoch | Training hours | Status |", "|---|---|---|---|---|---|---|---|---|---|"]

        def f(r, k, fmt):
            try:
                return fmt.format(float(r[k]))
            except (KeyError, TypeError, ValueError):
                return "–"

        def minutes(r):
            try:
                return f"{float(r['epoch_seconds']) / 60:.1f}"
            except (KeyError, TypeError, ValueError):
                return "–"
        L += [f"| {r['model']} | {r.get('seed', '–')} | {r.get('epochs', '–')} | {r['best_epoch']} | {f(r, 'valid_ap', '{:.4f}')} | "
              f"{f(r, 'test_ap', '{:.4f}')} | {f(r, 'parameters', '{:,.0f}')} | {minutes(r)} | "
              f"{f(r, 'train_hours', '{:.1f}')} | {r['status']} |" for r in rows if r.get("valid_ap")]
        L.append("")
    if any_rows:
        (out / "molbench.md").write_text("\n".join(L) + "\n")
    return any_rows


def overview(runs, out: Path, sysinfo: dict, queue: Path, has_molbench: bool) -> None:
    now = time.time()
    order = {"running": 0, "paused": 1, "finished": 2}
    runs = sorted(runs, key=lambda r: (order.get(r["state"], 3), r["code"], str(r["model"])))
    L = ["# Lab PC training progress", "",
         f"**Last updated: {local(now)}** (Dhaka time). Updates every 15 minutes. "
         f"If this is more than {STALE_MINUTES} minutes old, the lab PC is probably off (power cut).", "",
         "## Lab PC", "",
         f"- Training processes now: **{', '.join(sysinfo['procs']) if sysinfo['procs'] else 'none'}**",
         f"- GPU: {sysinfo.get('gpu', 'not readable')}",
         *[f"- {l.strip()}" for l in ((queue.parent / "cooler.txt").read_text().splitlines()
                                       if (queue.parent / "cooler.txt").exists() else []) if l.strip()],
         f"- RAM: {sysinfo['ram']} · disk: {sysinfo['disk']}",
         f"- PC {sysinfo['uptime']}", ""]
    if queue.exists():
        q = [l.strip() for l in queue.read_text().splitlines() if l.strip()]
        if q:
            L += ["## Queue", "", *[f"- {l}" for l in q], ""]
    L += ["## Models", ""]
    if runs:
        L += ["| Model | Code | Seed | State | Epoch | Latest val AP | Best val AP (epoch) | Test AP | Min/epoch | "
              "Trained | Time left | Updated |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in runs:
            last = r["rows"][-1]["val"] if r["rows"] else None
            be = f" ({r['best_epoch']})" if r["best_epoch"] else ""
            trained = fmt_hours(sum(x["seconds"] for x in r["rows"])) if r["rows"] else "–"
            L.append(f"| [{r['model']}](models/{r['id']}.md) | {r['code']} | {r['seed']} | {r['state']} | "
                     f"{r['done']}/{r['epochs']} | {fmt_ap(last)} | **{fmt_ap(r['best'])}**{be} | {r.get('test_cell', '–')} | "
                     f"{minutes_per_epoch(r)} | {trained} | {fmt_hours(r['left'], r['state'])} | {ago(r['updated'])} |")
        left = sum(r["left"] or 0 for r in runs if r["state"] != "finished")
        L += ["", f"Training time left for the started runs: about {fmt_hours(left)} (runs not yet started are not counted)."]
    else:
        L.append("_No BoundFormer or PairHGT run has started yet._")
    L += ["", "Validation AP decides everything; test AP is recorded only. BoundFormer's \"peek\" is the test score of "
          "its best-validation weights so far (every 5 epochs); the PairHGT notebook evaluates test once, after training. "
          "Open a model for every epoch, its curves and its settings."]
    if has_molbench:
        L += ["", "Finished molbench results: [molbench.md](molbench.md)"]
    (out / "README.md").write_text("\n".join(L) + "\n")


MAIN_ARMS = ("GPS_ema", "PairHGT")


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{m:+.4f} (n=1)"
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    return f"{m:+.4f} ± {sd:.4f} (n={len(xs)})"


def pairhgt_comparison(runs) -> list[str]:
    """Per seed: best validation AP and final test AP of GPS + EMA and PairHGT, raw with raw and EMA with EMA."""
    by = {(r["arm"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs if r["arm"] in MAIN_ARMS})
    if not seeds:
        return []

    def val(r, k):
        return None if r is None else (r["best"] if k == "raw" else r.get("ema_best"))

    def test(r, k):
        f = (r or {}).get("final") or {}
        return f[k]["test_ap"] if k in f else None

    def pair(a, b):
        return f"{fmt_ap(a)} / {fmt_ap(b)}"

    def diff(a, b):
        return None if a is None or b is None else b - a

    L = ["## GPS + EMA vs PairHGT, seed by seed", "",
         "Raw weights are compared with raw, EMA with EMA (values: raw / EMA). Validation AP is the best epoch's; "
         "test AP is evaluated once, after a run has finished. Δ = PairHGT − GPS + EMA.", "",
         "| Seed | GPS + EMA val | PairHGT val | Δ val | GPS + EMA test | PairHGT test | Δ test |",
         "|---|---|---|---|---|---|---|"]
    dv = {"raw": [], "ema": []}
    dt = {"raw": [], "ema": []}
    for s in seeds:
        g, h = by.get(("GPS_ema", s)), by.get(("PairHGT", s))
        both_done = g is not None and h is not None and g["state"] == "finished" and h["state"] == "finished"
        cells = []
        for fn, store in ((val, dv), (test, dt)):
            a = [fn(g, k) for k in ("raw", "ema")]
            b = [fn(h, k) for k in ("raw", "ema")]
            d = [diff(x, y) for x, y in zip(a, b)]
            if both_done:
                for k, x in zip(("raw", "ema"), d):
                    store[k].append(x)
            cells += [pair(*a), pair(*b), " / ".join("–" if x is None else f"{x:+.4f}" for x in d)]
        note = "" if both_done else " (running)"
        L.append(f"| {s}{note} | " + " | ".join(cells) + " |")
    L += ["", "Mean ± sample SD of the differences over seeds where both runs have finished:", "",
          "| | raw | EMA |", "|---|---|---|",
          f"| Δ validation AP | {mean_sd(dv['raw'])} | {mean_sd(dv['ema'])} |",
          f"| Δ test AP | {mean_sd(dt['raw'])} | {mean_sd(dt['ema'])} |", ""]
    return L


def pairhgt_site(runs, out: Path, outputs_dir: Path) -> None:
    """README, comparison and the raw files of the PairHGT notebook only (nothing else from the lab PC)."""
    now = time.time()
    order = {a: i for i, a in enumerate(MAIN_ARMS)}
    runs = sorted(runs, key=lambda r: (r["seed"], order.get(r["arm"], 9)))
    running = [r for r in runs if r["state"] == "running" and r["updated"] and now - r["updated"] < 3 * 3600]
    gpu = sh(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"])
    L = ["# PairHGT on ogbg-molpcba: confirmatory runs", "",
         f"**Last updated: {local(now)}** (Dhaka time). Updates every 15 minutes; if this is more than "
         f"{STALE_MINUTES} minutes old, the training PC is probably off.", "",
         "Notebook `ConfirmatoryPhase-Arm-PairHGT` (protocol v2, \"test once\"): arms GPS + EMA (control) and PairHGT, "
         "100 epochs, fresh seeds 101, 202, 323, 432, 543, on one NVIDIA RTX A4000.", ""]
    if running:
        r = running[0]
        L.append(f"Training now: **{r['model']}, seed {r['seed']}**, epoch {r['done']}/{r['epochs']}" +
                 (f" (GPU {gpu.split(',')[0].strip()} °C)" if gpu else ""))
    else:
        L.append("Training now: none of these runs.")
    L += ["", "## Runs", ""]
    if runs:
        L += ["| Run | Seed | State | Epoch | Best val AP raw (epoch) | Best val AP EMA (epoch) | Test AP raw / EMA | "
              "Min/epoch | Trained | Time left |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in runs:
            fin = r.get("final") or {}
            t = " / ".join(fmt_ap(fin[k]["test_ap"]) if k in fin else "–" for k in ("raw", "ema"))
            trained = fmt_hours(sum(x["seconds"] for x in r["rows"])) if r["rows"] else "–"
            L.append(f"| [{r['model']}](models/{r['id']}.md) | {r['seed']} | {r['state']} | {r['done']}/{r['epochs']} | "
                     f"{fmt_ap(r['best'])} ({r['best_epoch'] or '–'}) | {fmt_ap(r.get('ema_best'))} ({r.get('ema_best_epoch') or '–'}) | "
                     f"{t if fin else 'after training'} | {minutes_per_epoch(r)} | {trained} | {fmt_hours(r['left'], r['state'])} |")
        L.append("")
        L += pairhgt_comparison(runs)
    else:
        L += ["_No run has started yet._", ""]
    L += ["## Files", "", "`data/` holds each run's `progress.json` (full history, selected epochs, final test, settings) "
          "and each arm's `prereg.json`, copied unchanged."]
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    for r in runs:
        tag = r["source"].parent.parent.name
        dst = data / tag / r["source"].parent.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["source"], dst / "progress.json")
        pre = outputs_dir / tag / "prereg.json"
        if pre.exists():
            shutil.copy2(pre, data / tag / "prereg.json")
    (out / "README.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bf-runs", type=Path, default=DEFAULTS["bf_runs"])
    p.add_argument("--pairhgt", type=Path, default=DEFAULTS["pairhgt"])
    p.add_argument("--logs", type=Path, default=DEFAULTS["logs"])
    p.add_argument("--queue", type=Path, default=DEFAULTS["queue"])
    p.add_argument("--molbench", nargs="*", default=None, help="TITLE=CSV pairs")
    p.add_argument("--only", choices=["pairhgt"], default=None, help="pages of the PairHGT notebook only (shared repo)")
    p.add_argument("--pairhgt-outputs", type=Path, default=DEFAULTS["pairhgt_outputs"])
    a = p.parse_args(argv)
    sources = DEFAULTS["molbench"] if a.molbench is None else [tuple(s.split("=", 1)) for s in a.molbench]
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    if models.exists():
        shutil.rmtree(models)  # generated pages only: rebuilt every time
    models.mkdir()
    if a.only == "pairhgt":
        runs = pairhgt_runs(a.pairhgt)
        for r in runs:
            model_page(r, out, a.logs)
        pairhgt_site(runs, out, a.pairhgt_outputs)
        print(f"{local(time.time())}: {len(runs)} PairHGT run page(s) written to {out}")
        return
    runs = boundformer_runs(a.bf_runs) + pairhgt_runs(a.pairhgt)
    for r in runs:
        model_page(r, out, a.logs)
    has_mb = molbench_page(out, sources)
    overview(runs, out, system_info(), a.queue, has_mb)
    print(f"{local(time.time())}: {len(runs)} run page(s) written to {out}")


if __name__ == "__main__":
    main()
