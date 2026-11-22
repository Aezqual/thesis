"""Figures F1 to F12, tables T1 to T6, captions.md, contact_sheet.pdf and the zip for the PairHGT thesis (ogbg-molpcba).

Reads only: the run folders (progress.json, best_preds.npz, best_ema_preds.npz), prereg.json, the task names in the
OGB mapping file of the data cache, and data/F9_pair_channel_raw.npz (written by pair_channel.py). Writes only into
<base>/thesis_figures/ and <base>/thesis_figures_pairhgt_molpcba.zip. No training, no new test evaluation: every test
number comes from the saved test logits or from `final` in progress.json, and verify.py must have passed first.

usage: python make_figures.py --base BASE [--cache DIR] [--only F1,F3,...] [--no-zip]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pickle
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runs as R  # noqa: E402
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (style sets the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402

MAIN = ("GPS_ema", "PairHGT")
COMPARATORS = ("GPS_ema", "A_nogate_notrip", "A_gateonly_nobias")
METRICS = {"raw_val": "raw validation AP", "raw_test": "raw test AP", "ema_val": "EMA validation AP", "ema_test": "EMA test AP"}
BUCKETS = ["0", "1", "2", "3", "4", "5", "6", "7", ">7"]
GRID = np.linspace(0.0, 1.0, 501)
N_TEST_TASKS = 127      # checked below against the saved labels
TWO_LINE = {"GPS_ema": "GPS\n+ EMA", "PairHGT": "PairHGT", "A_nogate_notrip": "Gate fixed\nat 1", "A_gateonly_nobias": "Gate\nonly"}
OUT_FILES: dict[str, list[Path]] = {}
CAPTIONS: dict[str, str] = {}


# ============================================================================================ small helpers
def fnum(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.10g}"
    return str(x)


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fnum(r.get(c)) for c in cols])
    return path


def f4(x: float, sign: bool = False) -> str:
    return f"{x:+.4f}" if sign else f"{x:.4f}"


def text_label(ax, txt, s, x=0.03, y=0.97, ha="left", va="top"):
    ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=s["legend"])


def zero_line(ax, s, axis="y"):
    kw = dict(color="0.35", linewidth=s["thin"], zorder=0.5)
    (ax.axhline if axis == "y" else ax.axvline)(0.0, **kw)


def line_kw(arm, s, **extra):
    e = S.ENC[arm]
    d = dict(color=e["color"], linestyle=e["ls"], linewidth=s["lw"])
    d.update(extra)
    return d


def arm_handle(arm, s, ema=None, line=True, label=None):
    e = S.ENC[arm]
    mk = dict(marker=e["marker"], markersize=s["ms"], markeredgecolor=e["color"],
              markerfacecolor=(e["color"] if ema else "white")) if ema is not None else {}
    return Line2D([], [], color=e["color"], linestyle=e["ls"] if line else "none", linewidth=s["lw"], label=label or R.SHORT[arm], **mk)


def legend(ax, handles, s, **kw):
    kw.setdefault("loc", "best")
    return ax.legend(handles=handles, fontsize=s["legend"], frameon=False, **kw)


def register(fid: str, paths: list[Path]):
    OUT_FILES.setdefault(fid, []).extend(paths)


def plain_log_formatter():
    """Log-axis tick labels as powers of ten (10^-6 ... 10^0), the convention of ML papers; only exact decades are labelled."""
    def f(v, _):
        if v <= 0:
            return ""
        k = math.log10(v)
        if abs(k - round(k)) > 1e-9:
            return ""
        return rf"$10^{{{int(round(k))}}}$"
    return FuncFormatter(f)


# ============================================================================================ data
class Ctx:
    pass


def task_names(base: Path) -> list[str]:
    for p in [base / "data" / "ogb" / "ogbg_molpcba" / "mapping" / "mol.csv.gz"]:
        if p.exists():
            with gzip.open(p, "rt") as f:
                head = f.readline().strip().split(",")
            names = [h for h in head if h not in ("smiles", "mol_id")]
            if len(names) == 128:
                return names
    return [f"task {t}" for t in range(128)]


def load_context(base: Path, cache: Path | None) -> Ctx:
    c = Ctx()
    c.base, c.out = base, base / "thesis_figures"
    ver = c.out / "data" / "verification.json"
    if not ver.exists() or not json.loads(ver.read_text()).get("all_pass"):
        raise SystemExit("verification.json is missing or not all checks passed: run verify.py first (do not plot unverified numbers).")
    c.verification = json.loads(ver.read_text())
    c.runs = R.load_runs(base)
    assert len(c.runs) == 20, f"expected 20 runs, found {len(c.runs)}"
    c.res = R.results_table(c.runs)
    c.curves = {arm: {k: np.array([c.runs[(arm, s)].curve(k) for s in R.SEEDS]) for k in
                      ("val_ap", "ema_val_ap", "train_loss", "val_loss", "lr", "seconds", "train_seconds", "eval_seconds", "max_temp_c")}
                for arm in R.ARMS}
    c.names = task_names(base)
    key = None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        stamp = "|".join(f"{a}{s}{r.prog['final']['ema']['checkpoint_sha256_16']}{r.prog['final']['raw']['checkpoint_sha256_16']}" for (a, s), r in sorted(c.runs.items()))
        key = cache / f"heavy_{__import__('hashlib').sha256(stamp.encode()).hexdigest()[:16]}.pkl"
        if key.exists():
            c.heavy = pickle.loads(key.read_bytes())
            print("heavy metrics from cache", key)
    if not hasattr(c, "heavy"):
        c.heavy = compute_heavy(c)
        if key:
            key.write_bytes(pickle.dumps(c.heavy))
    h = c.heavy
    c.test_y_info = h["labels"]
    c.both = h["labels"]["both"]
    assert int(c.both.sum()) == N_TEST_TASKS
    # the per-task AP reproduces the recorded test AP of every run
    for (arm, kind), A in h["tap"].items():
        for i, seed in enumerate(R.SEEDS):
            rec = c.res[(arm, seed)][f"{kind}_test"]
            assert abs(np.nanmean(A[i]) - rec) < 1e-6, (arm, kind, seed, np.nanmean(A[i]), rec)
    return c


def compute_heavy(c: Ctx) -> dict:
    """Everything that needs the saved test logits: per-task AP (40 runs), per-task ROC-AUC, F6 curves, F7 calibration."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    t0 = time.time()
    ref = c.runs[("GPS_ema", 101)].preds("ema")
    y = ref["test_y"].astype(np.float64)
    lab = ~np.isnan(y)
    pos = np.nansum(y == 1, axis=0)
    neg = np.nansum(y == 0, axis=0)
    both = (pos > 0) & (neg > 0)
    labels = dict(n_lab=lab.sum(0), n_pos=pos, both=both, pos_rate=np.where(lab.sum(0) > 0, pos / np.maximum(lab.sum(0), 1), np.nan),
                  n_graphs=y.shape[0], labelled_fraction=float(lab.mean()), micro_pos_rate=float(np.nansum(y == 1) / lab.sum()))
    ylab_flat = y[lab]
    tap, tauc = {}, {}
    f6 = {}      # (panel, arm) -> (5, grid) arrays and scalars
    cal = {}
    for arm in R.ARMS:
        for kind in ("raw", "ema"):
            A = np.full((5, 128), np.nan)
            U = np.full((5, 128), np.nan)
            for i, seed in enumerate(R.SEEDS):
                r = c.runs[(arm, seed)]
                z = np.load(r.dir / ("best_preds.npz" if kind == "raw" else "best_ema_preds.npz"))
                assert np.array_equal(z["test_y"], ref["test_y"], equal_nan=True)
                s = z["test_logits"].astype(np.float64)
                A[i] = R.task_ap(y, s)
                if kind == "ema" and arm in MAIN:
                    roc_m = np.zeros((128, GRID.size))
                    pr_m = np.zeros((128, GRID.size))
                    for t in np.where(both)[0]:
                        m = lab[:, t]
                        fpr, tpr, _ = roc_curve(y[m, t], s[m, t])
                        roc_m[t] = np.interp(GRID, fpr, tpr)
                        U[i, t] = roc_auc_score(y[m, t], s[m, t])
                        p, rc, _ = precision_recall_curve(y[m, t], s[m, t])
                        env = np.maximum.accumulate(p)
                        pr_m[t] = np.interp(GRID, rc[::-1], env[::-1])
                    sf = s[lab]
                    fpr, tpr, _ = roc_curve(ylab_flat, sf)
                    p, rc, _ = precision_recall_curve(ylab_flat, sf)
                    env = np.maximum.accumulate(p)
                    for key, val in (("roc_micro", np.interp(GRID, fpr, tpr)), ("pr_micro", np.interp(GRID, rc[::-1], env[::-1])),
                                     ("roc_macro", roc_m[both].mean(0)), ("pr_macro", pr_m[both].mean(0))):
                        f6.setdefault((key, arm), np.zeros((5, GRID.size)))[i] = val
                    f6.setdefault(("auc_micro", arm), np.zeros(5))[i] = roc_auc_score(ylab_flat, sf)
                    f6.setdefault(("ap_micro", arm), np.zeros(5))[i] = average_precision_score(ylab_flat, sf)
                    f6.setdefault(("auc_macro", arm), np.zeros(5))[i] = np.nanmean(U[i][both])
                    f6.setdefault(("ap_macro", arm), np.zeros(5))[i] = np.nanmean(A[i][both])
                    cal.setdefault(arm, []).append(R.sigmoid(sf).astype(np.float32))
                del z, s
            tap[(arm, kind)] = A
            if kind == "ema" and arm in MAIN:
                tauc[(arm, kind)] = U
        print(f"  per-task metrics {arm}: {time.time() - t0:.0f} s", flush=True)
    calib = calibration(cal, ylab_flat.astype(bool))
    print(f"heavy metrics done in {time.time() - t0:.0f} s", flush=True)
    return dict(labels=labels, tap=tap, tauc=tauc, f6=f6, calib=calib)


def calibration(cal: dict, yb: np.ndarray, n_bins: int = 15) -> dict:
    out = {}
    for arm, plist in cal.items():
        P = np.concatenate(plist).astype(np.float64)
        Y = np.tile(yb, len(plist))
        edges = np.quantile(P, np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, P, side="right") - 1, 0, n_bins - 1)
        pooled_pred = np.bincount(idx, P, n_bins) / np.bincount(idx, minlength=n_bins)
        pooled_obs = np.bincount(idx, Y, n_bins) / np.bincount(idx, minlength=n_bins)
        n = yb.size
        seed_obs, seed_pred, ece_w, ece_c, brier = [], [], [], [], []
        for i, p in enumerate(plist):
            p = p.astype(np.float64)
            ii = idx[i * n:(i + 1) * n]
            cnt = np.bincount(ii, minlength=n_bins)
            seed_obs.append(np.bincount(ii, yb, n_bins) / np.maximum(cnt, 1))
            seed_pred.append(np.bincount(ii, p, n_bins) / np.maximum(cnt, 1))
            ece_w.append(ece(p, yb, np.linspace(0, 1, n_bins + 1)))
            ece_c.append(ece(p, yb, np.quantile(p, np.linspace(0, 1, n_bins + 1))))
            brier.append(float(np.mean((p - yb) ** 2)))
        hb = np.linspace(0, 1, 51)
        hist_neg = np.histogram(P[~Y], hb)[0] / max((~Y).sum(), 1)
        hist_pos = np.histogram(P[Y], hb)[0] / max(Y.sum(), 1)
        out[arm] = dict(edges=edges, pooled_pred=pooled_pred, pooled_obs=pooled_obs, count=np.bincount(idx, minlength=n_bins),
                        seed_obs=np.array(seed_obs), seed_pred=np.array(seed_pred), ece_w=np.array(ece_w), ece_c=np.array(ece_c),
                        brier=np.array(brier), hist_edges=hb, hist_neg=hist_neg, hist_pos=hist_pos,
                        n_pos=int(Y.sum()), n_neg=int((~Y).sum()))
    return out


def ece(p: np.ndarray, y: np.ndarray, edges: np.ndarray) -> float:
    k = edges.size - 1
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, k - 1)
    cnt = np.bincount(idx, minlength=k)
    sp = np.bincount(idx, p, k)
    sy = np.bincount(idx, y.astype(np.float64), k)
    nz = cnt > 0
    return float(np.sum(np.abs(sp[nz] - sy[nz])) / p.size)


def paired_stats(c: Ctx, a: str, b: str, key: str) -> dict:
    d = R.paired(c.res, a, b, key)
    t = R.t_interval(d)
    t["d"] = d
    return t


# ============================================================================================ figures
def fig_size(mode, w, h):
    return (S.SLIDE_W, S.SLIDE_H) if mode == "slide" else (w, h)


def F1(c: Ctx, mode: str):
    s = S.setup(mode)
    fig, axes = plt.subplots(1, 2, figsize=fig_size(mode, S.FULL, 2.5), sharey=True)
    ep = np.arange(1, 101)
    rows = []
    for j, (ax, kind, key) in enumerate(zip(axes, ("raw", "ema"), ("val_ap", "ema_val_ap"))):
        for arm in MAIN:
            A = c.curves[arm][key]
            ax.fill_between(ep, A.min(0), A.max(0), **S.band(arm))
            ax.plot(ep, A.mean(0), **line_kw(arm, s))
            for i, seed in enumerate(R.SEEDS):
                e = c.res[(arm, seed)][f"{kind}_epoch"]
                ax.plot(e, A[i, e - 1], zorder=3, **S.marker_kw(arm, kind == "ema", s))
                rows.append(dict(panel="ab"[j], weights=kind, series="selected", arm=arm, seed=seed, epoch=e, ap=A[i, e - 1]))
            for k in range(100):
                rows.append(dict(panel="ab"[j], weights=kind, series="curve", arm=arm, epoch=k + 1, mean=A[:, k].mean(), min=A[:, k].min(), max=A[:, k].max(),
                                 **{f"seed{sd}": A[i, k] for i, sd in enumerate(R.SEEDS)}))
        ax.set_xlim(0, 101)
        ax.set_ylim(0.20, 0.32)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Epoch")
        S.ap_axis(ax, "y", 3)
        text_label(ax, "Raw weights" if kind == "raw" else "EMA weights", s)
        legend(ax, [arm_handle(a, s, ema=(kind == "ema")) for a in MAIN], s, loc="lower right")
        if mode == "report":
            S.panel_label(ax, f"({'ab'[j]})", s)
    axes[0].set_ylabel("Validation AP")
    axes[1].tick_params(labelleft=True)
    fig.tight_layout(w_pad=1.5)
    register("F1", S.save(fig, c.out, "report" if mode == "report" else "slides", "F1_validation_curves"))
    if mode == "report":
        write_rows(c.out / "data" / "F1_validation_curves.csv", rows)
        below = {a: int(np.max(np.where((c.curves[a]["val_ap"].min(0) < 0.20) | (c.curves[a]["ema_val_ap"].min(0) < 0.20))[0]) + 1) for a in MAIN}
        CAPTIONS["F1"] = (
            "Validation AP per epoch for GPS + EMA and PairHGT, (a) raw weights and (b) EMA weights. Lines: mean over the 5 seeds; "
            "shaded band in the colour of the arm: minimum to maximum over the 5 seeds. Markers: the epoch selected for each seed "
            "on its own validation curve (hollow: raw, filled: EMA). The y axis starts at 0.20; the first "
            f"{max(below.values())} epochs lie partly below it. Validation AP is the macro AP over the 128 tasks.")


def F2(c: Ctx, mode: str):
    s = S.setup(mode)
    keys = ("raw_val", "raw_test", "ema_test")
    fig, axes = plt.subplots(1, 3, figsize=fig_size(mode, S.FULL, 2.0), sharex=True, sharey=True)
    ypos = {"GPS_ema": 2, "A_nogate_notrip": 1, "A_gateonly_nobias": 0}
    rows, allx = [], []
    for j, (ax, key) in enumerate(zip(axes, keys)):
        for comp in COMPARATORS:
            t = paired_stats(c, "PairHGT", comp, key)
            e = S.ENC[comp]
            y0 = ypos[comp]
            ax.plot(t["d"], np.full(5, y0 + 0.25), **S.marker_kw(comp, False, s))
            ax.errorbar([t["mean"]], [y0], xerr=[[t["mean"] - t["lo"]], [t["hi"] - t["mean"]]], color=e["color"], linewidth=s["lw"],
                        capsize=2.5 if mode == "report" else 5, capthick=s["lw"], zorder=3, **{k: v for k, v in S.marker_kw(comp, True, s).items()})
            allx += [t["lo"], t["hi"], *t["d"]]
            for i, seed in enumerate(R.SEEDS):
                rows.append(dict(panel="abc"[j], metric=key, comparison=f"PairHGT minus {R.SHORT[comp]}", series="seed", seed=seed, difference=t["d"][i]))
            rows.append(dict(panel="abc"[j], metric=key, comparison=f"PairHGT minus {R.SHORT[comp]}", series="mean", difference=t["mean"], sd=t["sd"],
                             ci95_lo=t["lo"], ci95_hi=t["hi"], t=t["t"], p=t["p"], seeds_positive=t["positive"]))
        zero_line(ax, s, "x")
        ax.set_xlabel({"raw_val": "Difference in raw\nvalidation AP", "raw_test": "Difference in raw\ntest AP",
                       "ema_test": "Difference in EMA\ntest AP"}[key])
        if mode == "report":
            S.panel_label(ax, f"({'abc'[j]})", s, x=-0.08 if j else -0.62)
    lim = max(abs(min(allx)), abs(max(allx))) * 1.12
    axes[0].set_xlim(-lim, lim)
    step = 0.01 if lim < 0.02 else 0.02
    axes[0].xaxis.set_major_locator(FixedLocator(np.arange(-np.floor(lim / step) * step, lim + 1e-12, step)))
    axes[0].xaxis.set_minor_locator(MultipleLocator(step / 2))
    for ax in axes:
        ax.xaxis.set_major_formatter(S.num_fmt(3))
    axes[0].set_ylim(-0.5, 2.6)
    axes[0].set_yticks([2, 1, 0])
    axes[0].set_yticklabels(["PairHGT minus\nGPS + EMA", "PairHGT minus\ngate fixed at 1", "PairHGT minus\ngate only"])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)                 # rows are categories: no y axis line, as in a forest plot
    fig.tight_layout(w_pad=1.0)
    register("F2", S.save(fig, c.out, "report" if mode == "report" else "slides", "F2_paired_differences"))
    if mode == "report":
        write_rows(c.out / "data" / "F2_paired_differences.csv", rows)
        m = {k: paired_stats(c, "PairHGT", "GPS_ema", k) for k in keys}
        CAPTIONS["F2"] = (
            "Paired differences between PairHGT and each comparator over the 5 seeds: (a) raw validation AP, (b) raw test AP, (c) EMA test AP. "
            "Each row compares PairHGT with the arm named on the left (PairHGT minus that arm; positive favours PairHGT). Hollow markers: the 5 "
            "per-seed differences; filled marker: their mean; bar: 95% t-interval (df 4). The vertical line marks 0. Against GPS + EMA the mean "
            f"differences are {f4(m['raw_val']['mean'], True)} (raw validation, 95% t-interval {f4(m['raw_val']['lo'], True)} to {f4(m['raw_val']['hi'], True)}), "
            f"{f4(m['raw_test']['mean'], True)} (raw test, {f4(m['raw_test']['lo'], True)} to {f4(m['raw_test']['hi'], True)}) and "
            f"{f4(m['ema_test']['mean'], True)} (EMA test, {f4(m['ema_test']['lo'], True)} to {f4(m['ema_test']['hi'], True)}). "
            "Test AP is the macro AP over the 127 test tasks with both classes; validation AP uses all 128 tasks.")


def F3(c: Ctx, mode: str):
    s = S.setup(mode)
    fig, axes = plt.subplots(1, 2, figsize=fig_size(mode, S.FULL, 2.6), sharey=True)
    x = np.arange(4)
    rows, ally = [], []
    for j, (ax, kind) in enumerate(zip(axes, ("raw", "ema"))):
        V = np.array([[c.res[(arm, seed)][f"{kind}_test"] for arm in R.F3_ORDER] for seed in R.SEEDS])
        for i, seed in enumerate(R.SEEDS):
            ax.plot(x, V[i], color="0.72", linewidth=s["thin"] * 1.2, zorder=1)
            for k, arm in enumerate(R.F3_ORDER):
                rows.append(dict(panel="ab"[j], weights=kind, series="seed", arm=arm, seed=seed, test_ap=V[i, k]))
        for k, arm in enumerate(R.F3_ORDER):
            m, lo, hi = R.mean_ci(V[:, k])
            e = S.ENC[arm]
            ax.errorbar([k], [m], yerr=[[m - lo], [hi - m]], color=e["color"], linewidth=s["lw"], capsize=2.5 if mode == "report" else 5,
                        capthick=s["lw"], zorder=3, **S.marker_kw(arm, kind == "ema", s, size=s["ms"] * 1.15))
            rows.append(dict(panel="ab"[j], weights=kind, series="mean", arm=arm, test_ap=m, ci95_lo=lo, ci95_hi=hi, sd=R.sample_sd(V[:, k])))
            ally += [lo, hi]
        ally += list(V.ravel())
        ax.set_xticks(x)
        ax.set_xticklabels([TWO_LINE[a] for a in R.F3_ORDER])
        ax.set_xlim(-0.4, 3.4)
        text_label(ax, "Raw weights" if kind == "raw" else "EMA weights", s)
        S.ap_axis(ax, "y", 3)
        S.hgrid(ax, s)
        if mode == "report":
            S.panel_label(ax, f"({'ab'[j]})", s)
    lo, hi = min(ally), max(ally)
    pad = 0.08 * (hi - lo)
    axes[0].set_ylim(lo - pad, hi + 2.2 * pad)
    axes[0].set_ylabel(f"Test AP (macro over {N_TEST_TASKS} tasks)")
    axes[1].tick_params(labelleft=True)
    fig.tight_layout(w_pad=1.5)
    register("F3", S.save(fig, c.out, "report" if mode == "report" else "slides", "F3_ablation_test_ap"))
    if mode == "report":
        write_rows(c.out / "data" / "F3_ablation_test_ap.csv", rows)
        CAPTIONS["F3"] = (
            "Test AP of the four arms, (a) raw weights and (b) EMA weights, each at the checkpoint selected on its own validation curve. "
            "Thin gray lines: one seed each, linking the same seed across arms. Markers: mean over the 5 seeds (hollow: raw, filled: EMA); "
            "bars: 95% t-interval over the 5 seeds (df 4). Test AP is the macro AP over the 127 test tasks with both classes. "
            "The y axis does not start at 0.")


def F4(c: Ctx, mode: str):
    s = S.setup(mode)
    ep = np.arange(1, 101)
    keys = ("train_loss", "val_loss", "lr") if mode == "report" else ("train_loss", "val_loss")
    if mode == "report":
        fig, axes = plt.subplots(3, 1, figsize=(S.FULL, 4.6), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(S.SLIDE_W, S.SLIDE_H))
    rows, above = [], {}
    lr = np.array([c.curves[a]["lr"] for a in R.ARMS]).reshape(-1, 100)
    assert np.allclose(lr, lr[0], rtol=0, atol=1e-15), "learning-rate schedule differs between runs"
    for j, (ax, key) in enumerate(zip(axes, keys)):
        if key == "lr":
            ax.plot(ep, lr[0], color="0.0", linewidth=s["lw"])
            ax.set_ylabel("Learning rate")
            ax.yaxis.set_major_formatter(S.num_fmt(4))
            ax.set_ylim(0, lr[0].max() * 1.08)
            text_label(ax, "Same schedule in all 20 runs", s, x=0.97, ha="right")
            for k in range(100):
                rows.append(dict(panel="c", quantity="lr", series="all runs", epoch=k + 1, value=lr[0, k]))
        else:
            late = []
            for arm in MAIN:
                A = c.curves[arm][key]
                ax.fill_between(ep, A.min(0), A.max(0), **S.band(arm))
                ax.plot(ep, A.mean(0), **line_kw(arm, s))
                late.append(A[:, 2:])
                for k in range(100):
                    rows.append(dict(panel="ab"[j], quantity=key, series="curve", arm=arm, epoch=k + 1, mean=A[:, k].mean(), min=A[:, k].min(), max=A[:, k].max(),
                                     **{f"seed{sd}": A[i, k] for i, sd in enumerate(R.SEEDS)}))
            L = np.concatenate(late)
            lo, hi = float(L.min()), float(L.max())
            pad = 0.06 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            allA = np.concatenate([c.curves[a][key] for a in MAIN])
            above[key] = [k + 1 for k in range(100) if allA[:, k].max() > hi + pad]
            ax.set_ylabel("Training loss (BCE)" if key == "train_loss" else "Validation loss (BCE)")
            ax.yaxis.set_major_formatter(S.num_fmt(3))
            if j == 0:
                legend(ax, [arm_handle(a, s) for a in MAIN], s, loc="upper right")
        if mode == "report":
            S.panel_label(ax, f"({'abc'[j]})", s, x=-0.09)
        ax.set_xlim(0, 101)
        if mode == "slide" or key == keys[-1]:
            ax.set_xlabel("Epoch")
    fig.tight_layout(h_pad=0.6)
    register("F4", S.save(fig, c.out, "report" if mode == "report" else "slides", "F4_training_dynamics"))
    if mode == "report":
        write_rows(c.out / "data" / "F4_training_dynamics.csv", rows)
        tl = c.curves["GPS_ema"]["train_loss"][:, :2].mean(0)
        lr_ = c.curves["GPS_ema"]["lr"][0]
        peak_ep = int(np.argmax(lr_)) + 1
        CAPTIONS["F4"] = (
            "Training dynamics of GPS + EMA and PairHGT: (a) training loss, (b) validation loss (masked binary cross-entropy over the labelled "
            "entries, raw weights), (c) learning rate. Lines: mean over the 5 seeds; shaded band in the colour of the arm: minimum to maximum over the 5 seeds. "
            f"The loss axes are cut to the range of epochs 3 to 100: epochs {', '.join(map(str, above['train_loss']))} of the training loss "
            f"(mean {tl[0]:.3f} and {tl[1]:.3f} for GPS + EMA) and epochs {', '.join(map(str, above['val_loss']))} of the validation loss lie above it. "
            f"The learning rate (one value per epoch) is the same in all 20 runs: linear warm-up from {lr_[0]:.0e} in epoch 1 to {lr_.max():.4f} in "
            f"epoch {peak_ep}, then cosine decay to {lr_[-1]:.1e} in epoch {len(lr_)}.")


def F5(c: Ctx, mode: str):
    s = S.setup(mode)
    fig, axes = plt.subplots(1, 2, figsize=fig_size(mode, S.FULL, 2.5), gridspec_kw=dict(width_ratios=[1.7, 1] if mode == "report" else [1.1, 1]))
    ep = np.arange(1, 101)
    rows = []
    ax = axes[0]
    for arm in R.ARMS:
        D = c.curves[arm]["ema_val_ap"] - c.curves[arm]["val_ap"]
        ax.plot(ep, D.mean(0), **line_kw(arm, s))
        for k in range(100):
            rows.append(dict(panel="a", series="mean over seeds", arm=arm, epoch=k + 1, ema_minus_raw_val_ap=D[:, k].mean(),
                             **{f"seed{sd}": D[i, k] for i, sd in enumerate(R.SEEDS)}))
    zero_line(ax, s)
    ax.set_xlim(0, 101)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("EMA minus raw\nvalidation AP")
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(S.num_fmt(3))
    if mode == "report":
        legend(ax, [arm_handle(a, s) for a in R.ARMS], s, loc="lower right", ncol=2)
    else:
        legend(ax, [arm_handle(a, s) for a in R.ARMS], s, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = axes[1]
    off = np.linspace(-0.16, 0.16, 5)
    for k, arm in enumerate(R.F3_ORDER):
        d = np.array([c.res[(arm, sd)]["ema_test"] - c.res[(arm, sd)]["raw_test"] for sd in R.SEEDS])
        ax.plot(k + off, d, **S.marker_kw(arm, False, s))
        ax.plot([k - 0.28, k + 0.28], [d.mean()] * 2, color=S.ENC[arm]["color"], linewidth=s["lw"] * 1.4)
        for i, sd in enumerate(R.SEEDS):
            rows.append(dict(panel="b", series="seed", arm=arm, seed=sd, ema_minus_raw_test_ap=d[i]))
        rows.append(dict(panel="b", series="mean", arm=arm, ema_minus_raw_test_ap=d.mean(), sd=R.sample_sd(d)))
    zero_line(ax, s)
    ax.set_xticks(range(4))
    ax.set_xticklabels([TWO_LINE[a] for a in R.F3_ORDER])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("EMA minus raw test AP")
    ax.yaxis.set_major_locator(MultipleLocator(0.002))
    ax.yaxis.set_major_formatter(S.num_fmt(3))
    if mode == "report":
        S.panel_label(axes[0], "(a)", s, x=-0.14)
        S.panel_label(axes[1], "(b)", s, x=-0.30)
    fig.tight_layout(w_pad=1.5)
    register("F5", S.save(fig, c.out, "report" if mode == "report" else "slides", "F5_ema_effect"))
    if mode == "report":
        write_rows(c.out / "data" / "F5_ema_effect.csv", rows)
        dm = {a: np.mean([c.res[(a, sd)]["ema_test"] - c.res[(a, sd)]["raw_test"] for sd in R.SEEDS]) for a in R.ARMS}
        CAPTIONS["F5"] = (
            "Effect of the weight average (EMA, decay 0.9995). (a) EMA minus raw validation AP per epoch, mean over the 5 seeds, for the four arms. "
            "(b) EMA minus raw test AP for each seed (hollow markers, each at the checkpoint selected on its own validation curve) and the mean "
            f"over the 5 seeds (horizontal line): GPS + EMA {f4(dm['GPS_ema'], True)}, gate only {f4(dm['A_gateonly_nobias'], True)}, "
            f"gate fixed at 1 {f4(dm['A_nogate_notrip'], True)}, PairHGT {f4(dm['PairHGT'], True)}. The horizontal line at 0 marks no difference.")


def F6(c: Ctx, mode: str):
    s = S.setup(mode)
    f6 = c.heavy["f6"]
    lab = c.heavy["labels"]
    panels = [("roc_micro", "a"), ("pr_micro", "b"), ("roc_macro", "c"), ("pr_macro", "d")]
    if mode == "report":
        fig, axs = plt.subplots(2, 2, figsize=(S.FULL, 5.0))
        axes = axs.ravel()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(S.SLIDE_W, S.SLIDE_H))
        panels = [panels[1], panels[3]]
    rows = []
    for ax, (key, pl) in zip(axes, panels):
        roc = key.startswith("roc")
        agg = "micro" if key.endswith("micro") else "macro"
        hs = []
        for arm in MAIN:
            A = f6[(key, arm)]
            ax.fill_between(GRID, A.min(0), A.max(0), **S.band(arm))
            ax.plot(GRID, A.mean(0), **line_kw(arm, s))
            sc = f6[(("auc_" if roc else "ap_") + agg, arm)]
            hs.append(arm_handle(arm, s, label=f"{R.SHORT[arm]}, {'AUC' if roc else 'AP'} {sc.mean():.4f}"))
            for g in range(0, GRID.size):
                rows.append(dict(panel=pl, curve=key, arm=arm, x=GRID[g], mean=A[:, g].mean(), min=A[:, g].min(), max=A[:, g].max(),
                                 **{f"seed{sd}": A[i, g] for i, sd in enumerate(R.SEEDS)}))
            rows.append(dict(panel=pl, curve=key, arm=arm, x="score", mean=sc.mean(), min=sc.min(), max=sc.max(),
                             **{f"seed{sd}": sc[i] for i, sd in enumerate(R.SEEDS)}))
        if roc:
            ax.plot([0, 1], [0, 1], color="0.7", linewidth=s["thin"], zorder=0.5)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            legend(ax, hs, s, loc="lower right")
        else:
            pr = lab["micro_pos_rate"] if agg == "micro" else float(np.mean(lab["pos_rate"][c.both]))
            ax.axhline(pr, color="0.55", linewidth=s["thin"], zorder=0.5)
            ax.text(0.02, pr + 0.015, f"{'positive rate' if agg == 'micro' else 'mean task positive rate'} {pr:.4f}", ha="left", va="bottom",
                    fontsize=s["legend"], color="0.3")
            rows.append(dict(panel=pl, curve=key, arm="positive rate", x="", mean=pr))
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            legend(ax, hs, s, loc="upper right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.0)
        ax.xaxis.set_major_formatter(S.num_fmt(1))
        ax.yaxis.set_major_formatter(S.num_fmt(1))
        text_label(ax, f"{'ROC' if roc else 'Precision and recall'}, {agg}", s, x=0.97, y=0.36 if roc else 0.74, ha="right")
        if mode == "report":
            S.panel_label(ax, f"({pl})", s, x=-0.14)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    register("F6", S.save(fig, c.out, "report" if mode == "report" else "slides", "F6_roc_pr"))
    if mode == "report":
        write_rows(c.out / "data" / "F6_roc_pr.csv", rows)
        CAPTIONS["F6"] = (
            "Exploratory analysis. Ranking quality on the test set, EMA weights, GPS + EMA and PairHGT: (a) ROC curve and (b) precision-recall "
            "curve over all labelled (molecule, task) entries pooled (micro); (c) ROC curve and (d) precision-recall curve averaged over the "
            f"{N_TEST_TASKS} test tasks with both classes (macro). Each seed's curve is evaluated on a common grid of 501 points (precision "
            "interpolated as the highest precision at equal or higher recall); lines: mean over the 5 seeds; shaded band in the colour of the arm: minimum to maximum over "
            "the 5 seeds. Legends: mean over the 5 seeds of ROC-AUC or AP; the macro AP is the official metric (mean of the per-task AP). "
            f"Horizontal line in (b): fraction of positives among the labelled entries ({lab['micro_pos_rate']:.4f}); in (d): mean positive rate "
            "of the tasks. The diagonal in (a) and (c) is a random ranking.")


def F7(c: Ctx, mode: str):
    s = S.setup(mode)
    cal = c.heavy["calib"]
    if mode == "report":
        fig, axes = plt.subplots(1, 3, figsize=(S.FULL, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(S.SLIDE_W * 0.55, S.SLIDE_H))
        axes = [ax0]
    rows = []
    ax = axes[0]
    lo_all = min(min(cal[a]["pooled_pred"].min(), cal[a]["seed_obs"][cal[a]["seed_obs"] > 0].min()) for a in MAIN)
    lo = 10 ** math.floor(math.log10(lo_all))
    assert all((cal[a]["seed_obs"] > 0).all() for a in MAIN), "a reliability bin has no positives in some seed (log axis)"
    ax.plot([lo, 1], [lo, 1], color="0.7", linewidth=s["thin"], zorder=0.5)
    for arm in MAIN:
        d = cal[arm]
        e = S.ENC[arm]
        yerr = [d["pooled_obs"] - d["seed_obs"].min(0), d["seed_obs"].max(0) - d["pooled_obs"]]
        ax.errorbar(d["pooled_pred"], d["pooled_obs"], yerr=yerr, color=e["color"], linestyle=e["ls"], linewidth=s["lw"] * 0.9,
                    elinewidth=s["thin"], capsize=0, **{k: v for k, v in S.marker_kw(arm, True, s, size=s["ms"] * 0.9).items() if k != "linestyle"})
        for b in range(len(d["pooled_pred"])):
            rows.append(dict(panel="a", arm=arm, bin=b + 1, bin_lo=d["edges"][b], bin_hi=d["edges"][b + 1], count_pooled=d["count"][b],
                             mean_predicted=d["pooled_pred"][b], observed=d["pooled_obs"][b], observed_min_seed=d["seed_obs"][:, b].min(),
                             observed_max_seed=d["seed_obs"][:, b].max()))
        rows.append(dict(panel="metrics", arm=arm, ece_equal_width_mean=d["ece_w"].mean(), ece_equal_width_sd=R.sample_sd(d["ece_w"]),
                         ece_equal_count_mean=d["ece_c"].mean(), ece_equal_count_sd=R.sample_sd(d["ece_c"]), brier_mean=d["brier"].mean(),
                         brier_sd=R.sample_sd(d["brier"]), **{f"ece_w_seed{sd}": d["ece_w"][i] for i, sd in enumerate(R.SEEDS)},
                         **{f"ece_c_seed{sd}": d["ece_c"][i] for i, sd in enumerate(R.SEEDS)}, **{f"brier_seed{sd}": d["brier"][i] for i, sd in enumerate(R.SEEDS)}))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    decades = [10.0 ** k for k in range(int(round(math.log10(lo))), 1)]
    ax.xaxis.set_major_locator(FixedLocator(decades[::-2][::-1]))      # every second decade, ending at 1
    ax.yaxis.set_major_locator(FixedLocator(decades))
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(plain_log_formatter())
        a_.set_minor_locator(NullLocator())
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    legend(ax, [Line2D([], [], **{**line_kw(a, s), **{k: v for k, v in S.marker_kw(a, True, s).items() if k != "linestyle"}}, label=R.SHORT[a]) for a in MAIN],
           s, loc="upper left")
    if mode == "report":
        S.panel_label(ax, "(a)", s, x=-0.24)
        ymin = 1.0
        for j, (ax, cls) in enumerate(zip(axes[1:], ("neg", "pos"))):
            for arm in MAIN:
                d = cal[arm]
                h = d[f"hist_{cls}"]
                ax.stairs(np.where(h > 0, h, np.nan), d["hist_edges"], baseline=None, **line_kw(arm, s))
                ymin = min(ymin, h[h > 0].min())
                for b in range(h.size):
                    rows.append(dict(panel="bc"[j], arm=arm, true_class=("negative" if cls == "neg" else "positive"), bin_lo=d["hist_edges"][b],
                                     bin_hi=d["hist_edges"][b + 1], fraction_of_class=h[b]))
            ax.set_yscale("log")
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xlabel("Predicted probability")
            ax.xaxis.set_major_formatter(S.num_fmt(1))
            text_label(ax, "True negatives" if cls == "neg" else "True positives", s, x=0.97, ha="right")
            S.panel_label(ax, f"({'bc'[j]})", s, x=-0.22 if j == 0 else -0.12)
        for ax in axes[1:]:
            ax.set_ylim(10 ** math.floor(math.log10(ymin)), 1.5)
            ax.yaxis.set_major_formatter(plain_log_formatter())
            ax.yaxis.set_minor_locator(NullLocator())
        axes[1].set_ylabel("Fraction of the class")
        axes[2].sharey(axes[1])
        axes[2].tick_params(labelleft=False)
    fig.tight_layout(w_pad=1.2)
    register("F7", S.save(fig, c.out, "report" if mode == "report" else "slides", "F7_calibration"))
    if mode == "report":
        write_rows(c.out / "data" / "F7_calibration.csv", rows)
        g, p = cal["GPS_ema"], cal["PairHGT"]

        def ms(x, d=4):
            return f"{x.mean():.{d}f} (SD {R.sample_sd(x):.{d}f})"
        hist_rel = 0.0                                              # largest relative difference between the two arms' histogram values
        for cls in ("neg", "pos"):
            a_, b_ = g[f"hist_{cls}"], p[f"hist_{cls}"]
            ok_ = (a_ > 0) & (b_ > 0)
            hist_rel = max(hist_rel, float(np.max(np.abs(b_[ok_] / a_[ok_] - 1))) * 100, float(np.max(np.abs(a_[ok_] / b_[ok_] - 1))) * 100)
        hist_rel = math.ceil(hist_rel)
        CAPTIONS["F7"] = (
            "Exploratory analysis. Calibration on the test set, EMA weights, GPS + EMA and PairHGT; each labelled (molecule, task) entry is one "
            "binary prediction (sigmoid of the saved logit). (a) Reliability diagram on log axes: 15 equal-count bins of the predictions pooled "
            "over the 5 seeds; markers: mean predicted probability and observed fraction of positives per bin; vertical bars: minimum to maximum "
            "over the 5 seeds of the observed fraction in the same bins; the diagonal is perfect calibration. (b, c) Distribution of the predicted "
            "probability for true negatives and true positives, 50 equal-width bins, pooled over the 5 seeds, as a fraction of the entries of that "
            f"class (log axis; empty bins are not drawn). The two arms differ by at most {hist_rel:.0f}% in any bin of (b) and (c), so their lines lie on "
            "top of each other at this scale (both are in data/F7_calibration.csv). Mean over the 5 seeds (sample SD): expected calibration error with 15 equal-width bins "
            f"{ms(g['ece_w'])} for GPS + EMA and {ms(p['ece_w'])} for PairHGT; with 15 equal-count bins {ms(g['ece_c'])} and {ms(p['ece_c'])}; "
            f"Brier score {ms(g['brier'], 5)} and {ms(p['brier'], 5)}.")


def F8(c: Ctx, mode: str):
    s = S.setup(mode)
    G = c.heavy["tap"][("PairHGT", "ema")] - c.heavy["tap"][("GPS_ema", "ema")]
    both = c.both
    idx = np.where(both)[0]
    mean = G[:, idx].mean(0)
    lo, hi = G[:, idx].min(0), G[:, idx].max(0)
    macro = paired_stats(c, "PairHGT", "GPS_ema", "ema_test")["mean"]
    assert abs(mean.mean() - macro) < 1e-6, (mean.mean(), macro)
    order = np.argsort(mean)
    pr = c.heavy["labels"]["pos_rate"][idx]
    n_up, n_down, n_zero = int((mean > 0).sum()), int((mean < 0).sum()), int((mean == 0).sum())
    if mode == "report":
        fig, axes = plt.subplots(1, 2, figsize=(S.FULL, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[1.8, 1]))
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(S.SLIDE_W, S.SLIDE_H))
        axes = [ax0]
    ax = axes[0]
    rk = np.arange(1, idx.size + 1)
    ax.vlines(rk, lo[order], hi[order], color="0.6", linewidth=s["thin"] * 0.9, zorder=1)
    ax.plot(rk, mean[order], linestyle="none", marker="o", markersize=s["ms"] * 0.55, color=S.ENC["PairHGT"]["color"], zorder=2)
    zero_line(ax, s)
    ax.set_xlim(0, idx.size + 1)
    ax.set_xlabel(f"Task, sorted by mean difference ({idx.size} tasks)")
    ax.set_ylabel("Difference in test AP\n(PairHGT minus GPS + EMA)")
    ax.yaxis.set_major_formatter(S.num_fmt(2))
    text_label(ax, f"{n_up} tasks above 0", s)
    text_label(ax, f"{n_down} tasks below 0", s, x=0.97, y=0.03, ha="right", va="bottom")
    if mode == "report":
        S.panel_label(ax, "(a)", s, x=-0.13)
        ax = axes[1]
        ax.plot(pr, mean, linestyle="none", marker="o", markersize=s["ms"] * 0.6, markerfacecolor="white", markeredgecolor=S.ENC["PairHGT"]["color"],
                markeredgewidth=0.6)
        zero_line(ax, s)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(plain_log_formatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Task positive rate (test, log scale)")
        ax.tick_params(labelleft=True)
        S.panel_label(ax, "(b)", s, x=-0.16)
    fig.tight_layout(w_pad=1.5)
    register("F8", S.save(fig, c.out, "report" if mode == "report" else "slides", "F8_per_task_gain"))
    if mode == "report":
        from scipy.stats import spearmanr
        rho, pval = spearmanr(pr, mean)
        rows = [dict(rank=int(np.where(order == k)[0][0]) + 1, task_index=int(t), task=c.names[t], positive_rate=c.heavy["labels"]["pos_rate"][t],
                     mean_difference=mean[k], min_seed=lo[k], max_seed=hi[k], seeds_positive=int((G[:, t] > 0).sum()),
                     **{f"seed{sd}": G[i, t] for i, sd in enumerate(R.SEEDS)}) for k, t in enumerate(idx)]
        rows.sort(key=lambda r: r["rank"])
        write_rows(c.out / "data" / "F8_per_task_gain.csv", rows)
        write_rows(c.out / "data" / "F8_per_task_gain_summary.csv",               # summary in its own file (no column reused for another meaning)
                   [dict(tasks=int(idx.size), mean_difference_over_tasks=mean.mean(), macro_difference_ema_test=float(np.mean(G[:, idx].mean(1))),
                         tasks_above_0=n_up, tasks_below_0=n_down, spearman_rho_gain_vs_positive_rate=rho, spearman_p=pval)])
        c.f8 = dict(mean=mean, idx=idx, n_up=n_up, n_down=n_down, rho=rho, p=pval, G=G)
        excl = [c.names[t] for t in np.where(~both)[0]]
        CAPTIONS["F8"] = (
            f"Exploratory analysis. Per-task difference in test AP, PairHGT minus GPS + EMA, EMA weights, for the {idx.size} test tasks with both "
            f"classes (task {', '.join(excl)} has only one class in the test split). (a) Tasks sorted by the mean difference over the 5 seeds "
            "(markers); vertical lines: minimum to maximum of the 5 per-seed differences. "
            f"{n_up} tasks lie above 0 and {n_down} below; the mean over tasks is {f4(mean.mean(), True)}, which equals the macro difference. "
            f"(b) The same mean difference against the fraction of positives of the task in the test split (log axis); Spearman rank correlation "
            f"{rho:.2f} (p = {pval:.2g}, descriptive). The horizontal line marks 0.")


def F9(c: Ctx, mode: str):
    s = S.setup(mode)
    z = np.load(c.out / "data" / "F9_pair_channel_raw.npz")
    seeds = [int(x) for x in z["seeds"]]
    assert seeds == list(R.SEEDS)
    stats_ = {}
    for kind in ("gate", "bias"):
        per_head = np.array([z[f"s{sd}_{kind}_sum"] / z[f"s{sd}_{kind}_count"][:, :, None] for sd in seeds])        # (5, L, 9, H)
        sq = np.array([z[f"s{sd}_{kind}_sqsum"] / z[f"s{sd}_{kind}_count"][:, :, None] for sd in seeds])
        pair_sd = np.sqrt(np.maximum(sq - per_head ** 2, 0))
        stats_[kind] = dict(head=per_head, mean=per_head.mean(-1), pair_sd=pair_sd, count=np.array([z[f"s{sd}_{kind}_count"] for sd in seeds]))
    rows = []
    for kind in ("gate", "bias"):
        st = stats_[kind]
        M = st["mean"]
        for l in range(M.shape[1]):
            for b in range(M.shape[2]):
                rows.append(dict(quantity=kind, layer=l + 1, distance=BUCKETS[b], head="mean of 4", mean=M[:, l, b].mean(), seed_sd=R.sample_sd(M[:, l, b]),
                                 seed_min=M[:, l, b].min(), seed_max=M[:, l, b].max(), pairs_per_seed=int(st["count"][0, l, b]),
                                 **{f"seed{sd}": M[i, l, b] for i, sd in enumerate(seeds)}))
                for h in range(st["head"].shape[-1]):
                    H = st["head"][:, l, b, h]
                    rows.append(dict(quantity=kind, layer=l + 1, distance=BUCKETS[b], head=h + 1, mean=H.mean(), seed_sd=R.sample_sd(H),
                                     seed_min=H.min(), seed_max=H.max(), within_seed_pair_sd_mean=st["pair_sd"][:, l, b, h].mean(),
                                     **{f"seed{sd}": H[i] for i, sd in enumerate(seeds)}))

    def heat(ax, A, vmin, vmax, fmt, label, cbar=True, fs=None, dec=2, cmap=None):
        cm = plt.get_cmap(cmap or S.CMAP_SEQ)
        # vector cells (one rectangle per cell; edges in the face colour, so no seams between cells), row 0 at the top as in a table
        im = ax.pcolormesh(np.arange(A.shape[1] + 1) - 0.5, np.arange(A.shape[0] + 1) - 0.5, A, cmap=cm, vmin=vmin, vmax=vmax,
                           shading="flat", edgecolors="face", linewidth=0.25)
        ax.set_xlim(-0.5, A.shape[1] - 0.5)
        ax.set_ylim(A.shape[0] - 0.5, -0.5)
        for (i, j), v in np.ndenumerate(A):
            r_, g_, b_, _ = cm((v - vmin) / (vmax - vmin) if vmax > vmin else 0.0)
            lum = 0.299 * r_ + 0.587 * g_ + 0.114 * b_                        # text colour from the cell's brightness
            ax.text(j, i, S.num(v, dec), ha="center", va="center", fontsize=fs or s["legend"],
                    color="white" if lum < 0.5 else "black")
        ax.set_xticks(range(A.shape[1]))
        ax.set_xticklabels(BUCKETS)
        ax.set_yticks(range(A.shape[0]))
        ax.set_yticklabels([str(i + 1) for i in range(A.shape[0])])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if cbar:
            cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.02, aspect=15)
            cb.set_label(label, fontsize=s["legend"])
            cb.ax.tick_params(labelsize=s["legend"], length=2, width=s["thin"])
            cb.outline.set_linewidth(s["thin"])
        return im

    gm, bm = stats_["gate"]["mean"].mean(0), stats_["bias"]["mean"].mean(0)
    fig, axes = plt.subplots(1, 2, figsize=fig_size(mode, S.FULL, 2.3))
    cfs = None if mode == "report" else 13
    heat(axes[0], gm, 0.0, 1.0, "{:.2f}", "Mean value gate", fs=cfs)
    bl = math.ceil(np.abs(bm).max() * 2) / 2
    heat(axes[1], bm, -bl, bl, "{:.1f}", "Mean attention bias", dec=1, fs=cfs, cmap=S.CMAP_DIV)
    for j, ax in enumerate(axes):
        ax.set_xlabel("Shortest-path distance (hops)")
        ax.set_ylabel("Layer")
        if mode == "report":
            S.panel_label(ax, f"({'ab'[j]})", s, x=-0.12, y=1.03)
    fig.tight_layout(w_pad=2.0)
    register("F9", S.save(fig, c.out, "report" if mode == "report" else "slides", "F9_pair_channel"))
    if mode != "report":
        return
    write_rows(c.out / "data" / "F9_pair_channel.csv", rows)
    # appendix: per head
    s = S.setup("report")
    # grid layout: one row per head, one column per quantity, one shared colour bar per column (no repeated colour bars)
    fig, axes = plt.subplots(4, 2, figsize=(S.FULL, 6.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04, hspace=0.03, wspace=0.06)
    gh, bh = stats_["gate"]["head"].mean(0), stats_["bias"]["head"].mean(0)
    blh = math.ceil(np.abs(bh).max() * 2) / 2
    for h in range(4):
        im_g = heat(axes[h, 0], gh[:, :, h], 0.0, 1.0, "{:.2f}", "", cbar=False, fs=6.5)
        im_b = heat(axes[h, 1], bh[:, :, h], -blh, blh, "{:.1f}", "", cbar=False, fs=6.5, dec=1, cmap=S.CMAP_DIV)
        for k in range(2):
            axes[h, k].set_ylabel("Layer")
            if h == 3:
                axes[h, k].set_xlabel("Shortest-path distance (hops)")
            else:
                axes[h, k].tick_params(labelbottom=False)
        axes[h, 0].annotate(f"Head {h + 1}", xy=(0, 0.5), xycoords="axes fraction", xytext=(-30, 0), textcoords="offset points",
                            rotation=90, ha="center", va="center", fontsize=s["fs"], fontweight="bold")
    axes[0, 0].set_title("Mean value gate", fontsize=s["fs"], pad=4)
    axes[0, 1].set_title("Mean attention bias", fontsize=s["fs"], pad=4)
    for col, im_ in ((0, im_g), (1, im_b)):
        cb = fig.colorbar(im_, ax=axes[:, col], location="right", fraction=0.05, pad=0.02, aspect=45)
        cb.ax.tick_params(labelsize=s["legend"], length=2, width=s["thin"])
        cb.outline.set_linewidth(s["thin"])
    register("F9", S.save(fig, c.out, "appendix", "F9b_pair_channel_per_head"))
    # appendix: seed-to-seed SD
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL, 2.3))
    gs, bs = stats_["gate"]["mean"].std(0, ddof=1), stats_["bias"]["mean"].std(0, ddof=1)
    heat(axes[0], gs, 0.0, max(gs.max(), 1e-9), "{:.2f}", "Seed SD of the mean gate")
    heat(axes[1], bs, 0.0, max(bs.max(), 1e-9), "{:.2f}", "Seed SD of the mean bias")
    for j, ax in enumerate(axes):
        ax.set_xlabel("Shortest-path distance (hops)")
        ax.set_ylabel("Layer")
        S.panel_label(ax, f"({'ab'[j]})", s, x=-0.12, y=1.03)
    fig.tight_layout(w_pad=2.0)
    register("F9", S.save(fig, c.out, "appendix", "F9c_pair_channel_seed_sd"))
    c5 = json.loads((c.out / "data" / "check5_ema_reproduction.json").read_text())
    worst = max(r["abs_diff"] for r in c5["results"])
    c.f9 = dict(gm=gm, bm=bm, gs=gs, bs=bs)
    CAPTIONS["F9"] = (
        "Exploratory analysis. Pair channel of PairHGT, EMA weights, validation molecules only. (a) Mean value gate sigmoid(W_g LN(p_ij)), "
        "which multiplies the attention weight of atom pair (i, j) after the softmax (it is not renormalised). (b) Mean attention bias "
        "W_b LN(p_ij), added to the attention score before the softmax; because the softmax of each query atom ignores a constant shift, "
        "only differences between the columns of a row matter, not the absolute level. Rows: layers 1 to 5; columns: shortest-path distance "
        "in bonds (0 is the atom with itself; >7 includes pairs in different fragments of the same molecule). Each cell: mean over all valid "
        "atom pairs, the 4 heads and the 5 seeds (gate with 2 decimals, bias with 1); padded atoms are excluded. The seed-to-seed SD is up to "
        f"{gs.max():.2f} for the gate and {bs.max():.2f} for the bias (appendix F9c and data/F9_pair_channel.csv); per-head maps are in appendix "
        f"F9b. The rebuilt models reproduce the recorded validation AP of each seed within {worst:.7f} (verification check 5).")
    CAPTIONS["F9b"] = ("Appendix to F9, exploratory analysis: the same maps per attention head (rows: heads 1 to 4; left column: mean value "
                       "gate, 2 decimals; right column: mean attention bias, 1 decimal, full precision in data/F9_pair_channel.csv; one colour "
                       "scale per column), mean over the 5 seeds, EMA weights, validation molecules only.")
    CAPTIONS["F9c"] = ("Appendix to F9, exploratory analysis: sample SD over the 5 seeds of the head-averaged maps of F9, (a) value gate and "
                       "(b) attention bias.")


def F10(c: Ctx, mode: str):
    """(a) test AP against parameters: published points on a log parameter axis (left) and the four arms of this study, which all have
    9.74 to 9.75 M parameters, on their own axis by arm (right; same y axis); nothing is drawn at a parameter count it does not have.
    (b) minutes per epoch."""
    s = S.setup(mode)
    rep = mode == "report"
    fig = plt.figure(figsize=fig_size(mode, S.FULL, 4.3))
    # (a) on top: literature | this study (same y axis); (b) below, full width (report and slide alike)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1.15], width_ratios=[1.2, 1.0], hspace=0.62 if rep else 0.75, wspace=0.05)
    ax_l, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, :])
    ax_o = fig.add_subplot(gs[0, 1], sharey=ax_l)
    rows = []
    ax = ax_l
    for (name, apv, sd, n) in R.LITERATURE:
        ax.errorbar([n], [apv], yerr=[[sd], [sd]] if sd else None, color="0.55", marker="X", markersize=s["ms"] * 1.05, linestyle="none",
                    elinewidth=s["thin"], capsize=1.5 if mode == "report" else 3, zorder=2)
        rows.append(dict(series="literature", name=name, test_ap=apv, sd=sd, params=n))
    lab_off = {"GraphGPS": (-4, -4, "right", "top"), "PDF": (0, 6, "center", "bottom"), "PAS": (5, 3, "left", "bottom"),
               "GINE+bot": (-5, 3, "right", "bottom"), "CRaWl": (5, 0, "left", "center"), "GatedGCN+": (0, -6, "center", "top")}
    for (name, apv, sd, n) in R.LITERATURE:
        dx, dy, ha, va = lab_off[name]
        ax.annotate(name, (n, apv), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=s["legend"] - (0.5 if mode == "report" else 2),
                    color="0.35")
    p_lo, p_hi = min(R.PARAMS.values()), max(R.PARAMS.values())
    ax.axvspan(p_lo * 0.995, p_hi * 1.005, color="0.85", linewidth=0, zorder=0.5)          # where the four arms of this study sit (9.74 to 9.75 M)
    ax.text(p_hi * 1.03, 0.3095, "this study\n(right)", ha="left", va="top", fontsize=s["legend"] - (0.5 if mode == "report" else 2), color="0.35")
    ax.set_xscale("log")
    ax.set_xlim(3.2e6, 1.45e7)
    ax.xaxis.set_major_locator(FixedLocator([4e6, 6e6, 8e6, 1e7, 1.4e7]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel(f"Test AP (macro over {N_TEST_TASKS} tasks)")
    ax.set_ylim(0.2825, 0.3115)
    S.ap_axis(ax, "y", 3)
    hs = [Line2D([], [], linestyle="none", marker="X", markersize=s["ms"], color="0.55", label="published (10 seeds)"),
          Line2D([], [], linestyle="none", marker="o", markersize=s["ms"], markerfacecolor="white", markeredgecolor="0.0", label="this study, raw (5 seeds)"),
          Line2D([], [], linestyle="none", marker="o", markersize=s["ms"], markerfacecolor="0.0", markeredgecolor="0.0", label="this study, EMA (5 seeds)")]
    if rep:
        legend(ax, hs, s, loc="lower left", handletextpad=0.3, labelspacing=0.3)
    else:                                                      # slide fonts are large: one row above the two upper panels
        fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=s["legend"], bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.6)
    ax = ax_o
    for k, arm in enumerate(R.F3_ORDER):
        for kind, dxk in (("raw", -0.17), ("ema", 0.17)):
            v = np.array([c.res[(arm, sd)][f"{kind}_test"] for sd in R.SEEDS])
            e = S.ENC[arm]
            ax.errorbar([k + dxk], [v.mean()], yerr=[[R.sample_sd(v)], [R.sample_sd(v)]], color=e["color"], elinewidth=s["thin"] * 1.6,
                        capsize=1.5 if mode == "report" else 3, zorder=3, **S.marker_kw(arm, kind == "ema", s))
            rows.append(dict(series="this study", name=f"{R.SHORT[arm]} ({kind})", test_ap=v.mean(), sd=R.sample_sd(v), params=R.PARAMS[arm],
                             x_position=k + dxk))
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([TWO_LINE[a] for a in R.F3_ORDER])
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.text(0.5, 0.025, f"this study: {p_lo / 1e6:.2f} to {p_hi / 1e6:.2f} M parameters", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=s["legend"] - (0.5 if mode == "report" else 2), color="0.35")
    ax = ax_c                                                  # (b) minutes per epoch, horizontal stacked bars (arm names readable)
    yy = np.arange(4)[::-1]
    tr = np.array([[np.median(c.curves[a]["train_seconds"][i]) / 60 for i in range(5)] for a in R.F3_ORDER])
    ev = np.array([[np.median(c.curves[a]["eval_seconds"][i]) / 60 for i in range(5)] for a in R.F3_ORDER])
    tot = tr + ev
    for k, arm in enumerate(R.F3_ORDER):                      # bars in the colour of the arm: dark part training, light part validation
        col = S.ENC[arm]["color"]
        ax.barh(yy[k], tr.mean(1)[k], height=0.6, color=col, edgecolor=col, linewidth=s["thin"])
        ax.barh(yy[k], ev.mean(1)[k], left=tr.mean(1)[k], height=0.6, color=mcolors.to_rgba(col, 0.28), edgecolor=col, linewidth=s["thin"])
    ax.errorbar(tot.mean(1), yy, xerr=[tot.mean(1) - tot.min(1), tot.max(1) - tot.mean(1)], color="0.0", linestyle="none", elinewidth=s["thin"], capsize=2)
    for k in range(4):
        ax.text(tot[k].max() + 0.06, yy[k], f"{tot[k].mean():.2f}", ha="left", va="center", fontsize=s["legend"])
        rows.append(dict(series="minutes per epoch", name=R.SHORT[R.F3_ORDER[k]], train_min=tr[k].mean(), validation_min=ev[k].mean(), total_min=tot[k].mean(),
                         total_min_seed_min=tot[k].min(), total_min_seed_max=tot[k].max()))
    ax.set_yticks(yy)
    ax.set_yticklabels([R.SHORT[a] for a in R.F3_ORDER])
    ax.set_xlabel("Minutes per epoch")
    ax.set_xlim(0, tot.max() * 1.62)                           # room on the right for the legend
    ax.set_ylim(-0.6, 3.6)
    ax.xaxis.set_major_formatter(S.num_fmt(0))
    ax.legend(handles=[Patch(facecolor="0.3", edgecolor="0.3", linewidth=s["thin"], label="training"),
                       Patch(facecolor=mcolors.to_rgba("0.3", 0.28), edgecolor="0.3", linewidth=s["thin"], label="validation (raw and EMA)")],
              fontsize=s["legend"], frameon=False, loc="upper right")
    if rep:
        S.panel_label(ax_l, "(a)", s, x=-0.22)
        S.panel_label(ax_c, "(b)", s, x=-0.105, y=1.04)
    register("F10", S.save(fig, c.out, "report" if mode == "report" else "slides", "F10_cost"))
    if mode == "report":
        write_rows(c.out / "data" / "F10_cost.csv", rows)
        CAPTIONS["F10"] = (
            "Cost. (a) Test AP against the number of parameters. Left, log axis: gray crosses, published results with 10 seeds and no external "
            "data, as given in the task "
            "(GraphGPS, Rampasek et al., NeurIPS 2022, with its SD; the others from the OGB leaderboard, checked 1 Nov 2026), not re-run here; "
            "the gray band marks 9.74 to 9.75 million parameters, the size of all four arms of this study. Right, same y axis: the four arms of this "
            "study, which all have that size, mean over 5 seeds with bars of plus and minus one sample SD (hollow: raw weights, filled: EMA weights). "
            "The comparison is descriptive: different seed counts and training setups, no ranking or parity claim. (b) Minutes per epoch on the "
            "RTX A4000 (dark part of the bar: training; light part: validation of the raw and the EMA weights; bars in the colour of the arm), "
            "the median over the 100 epochs of each run, then the mean over "
            "the 5 seeds; error bars on the total: minimum to maximum over the 5 seeds; the number is the mean total.")


def F11(c: Ctx, mode: str):
    s = S.setup(mode)
    fig, ax = plt.subplots(1, 1, figsize=fig_size(mode, S.HALF, 2.6) if mode == "report" else (S.SLIDE_W * 0.7, S.SLIDE_H))
    ns = np.arange(3, 21)
    oi = S.OKABE_ITO
    style_ = {"raw_val": dict(color=oi["gray"], linestyle=":", marker="o", mfc="white"), "raw_test": dict(color=oi["sky_blue"], linestyle="-", marker="o", mfc="white"),
              "ema_test": dict(color=oi["blue"], linestyle="--", marker="o", mfc=oi["blue"])}
    names = {"raw_val": "raw validation", "raw_test": "raw test", "ema_test": "EMA test"}
    rows, hs, summ = [], [], []
    for key in ("raw_val", "raw_test", "ema_test"):
        t = paired_stats(c, "PairHGT", "GPS_ema", key)
        dd = np.array([R.detectable_difference(t["sd"], int(n)) for n in ns])
        st = style_[key]
        ax.plot(ns, dd, color=st["color"], linestyle=st["linestyle"], linewidth=s["lw"], marker=st["marker"], markersize=s["ms"] * 0.8,
                markerfacecolor=st["mfc"], markeredgecolor=st["color"])
        ax.axhline(t["mean"], color=st["color"], linestyle=st["linestyle"], linewidth=s["thin"], zorder=0.8)
        obs_lab = f"observed {S.num(t['mean'], 4, True)}" if key == "raw_val" else f"observed, {names[key]} {S.num(t['mean'], 4, True)}"
        ax.text(20.3, t["mean"] + 0.00012, obs_lab, ha="right", va="bottom", fontsize=s["legend"] - (0.5 if mode == "report" else 0), color="0.3")
        need = next((int(n) for n, v in zip(ns, dd) if v <= abs(t["mean"])), None)
        hs.append(Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=s["lw"], marker=st["marker"], markersize=s["ms"] * 0.8,
                         markerfacecolor=st["mfc"], markeredgecolor=st["color"], label=f"{names[key]} (SD {t['sd']:.4f})"))
        for n, v in zip(ns, dd):
            rows.append(dict(metric=key, seeds=int(n), detectable_difference=v, sd_paired=t["sd"], observed_mean_difference=t["mean"]))
        summ.append(dict(metric=key, sd_paired=t["sd"], observed_mean_difference=t["mean"], detectable_difference_at_5_seeds=float(R.detectable_difference(t["sd"], 5)),
                         smallest_seeds_detecting_observed=need))        # summary in its own file (no column reused for another meaning)
        c.__dict__.setdefault("f11", {})[key] = dict(sd=t["sd"], mean=t["mean"], need=need, at5=float(R.detectable_difference(t["sd"], 5)))
    ax.axvline(5, color="0.75", linewidth=s["thin"], zorder=0.5)
    ax.text(5.2, 0.00015, "5 seeds (this study)", fontsize=s["legend"] - (0.5 if mode == "report" else 0), va="bottom", ha="left", color="0.3")
    ax.set_xlim(2.5, 20.5)
    ax.set_ylim(0, None)
    ax.set_xticks([3, 5, 10, 15, 20])
    ax.set_xlabel("Number of seeds (paired)")
    ax.set_ylabel("Smallest detectable difference\nin AP (80% power)")
    ax.yaxis.set_major_formatter(S.num_fmt(3))
    legend(ax, hs, s, loc="upper right")
    fig.tight_layout()
    register("F11", S.save(fig, c.out, "report" if mode == "report" else "slides", "F11_power"))
    if mode == "report":
        write_rows(c.out / "data" / "F11_power.csv", rows)
        write_rows(c.out / "data" / "F11_power_summary.csv", summ)
        f = c.f11
        CAPTIONS["F11"] = (
            "Planning. Smallest true mean difference that a two-sided paired t-test (alpha 0.05, df n minus 1) detects with 80% power, against the "
            "number of paired seeds n, for PairHGT minus GPS + EMA. Each curve uses the observed sample SD of the 5 paired differences of that metric "
            "(in the legend), taken as the true SD. Thin horizontal lines: the observed mean differences "
            f"({f4(f['raw_val']['mean'], True)}, {f4(f['raw_test']['mean'], True)} and {f4(f['ema_test']['mean'], True)}). With 5 seeds the "
            f"detectable difference is {f['raw_val']['at5']:.4f} (raw validation), {f['raw_test']['at5']:.4f} (raw test) and {f['ema_test']['at5']:.4f} "
            "(EMA test). The vertical line marks the 5 seeds of this study. The power is computed with the noncentral t distribution.")


def F12(c: Ctx, mode: str):
    if mode != "report":
        return
    s = S.setup("report")
    for kind, key, name in (("raw", "val_ap", "F12a_validation_curves_per_seed_raw"), ("ema", "ema_val_ap", "F12b_validation_curves_per_seed_ema")):
        fig, axs = plt.subplots(2, 3, figsize=(S.FULL, 4.3), sharex=True, sharey=True)
        axes = axs.ravel()
        rows = []
        ep = np.arange(1, 101)
        for i, seed in enumerate(R.SEEDS):
            ax = axes[i]
            for arm in R.ARMS:
                v = c.curves[arm][key][i]
                ax.plot(ep, v, **line_kw(arm, s, linewidth=s["lw"] * 0.85))
                e = c.res[(arm, seed)][f"{kind}_epoch"]
                ax.plot(e, v[e - 1], zorder=3, **S.marker_kw(arm, kind == "ema", s))
                for k in range(100):
                    rows.append(dict(seed=seed, arm=arm, epoch=k + 1, ap=v[k], selected=(k + 1 == e)))
            ax.set_ylim(0.16, 0.32)
            ax.set_yticks([0.16, 0.20, 0.24, 0.28, 0.32])
            ax.set_xlim(0, 101)
            ax.set_xticks([0, 50, 100])
            S.ap_axis(ax, "y", 2)
            text_label(ax, f"Seed {seed}", s, x=0.97, y=0.04, ha="right", va="bottom")
            S.panel_label(ax, f"({'abcde'[i]})", s, x=-0.2)
            if i % 3 == 0:
                ax.set_ylabel(f"Validation AP ({'raw' if kind == 'raw' else 'EMA'})")
            if i >= 2:
                ax.set_xlabel("Epoch")
                ax.tick_params(labelbottom=True)
        axes[5].axis("off")
        legend(axes[5], [arm_handle(a, s, ema=(kind == "ema")) for a in R.ARMS], s, loc="center", title=None)
        axes[5].text(0.5, 0.12, "Markers: selected epoch", transform=axes[5].transAxes, ha="center", fontsize=s["legend"])
        fig.tight_layout(h_pad=1.0, w_pad=0.8)
        register("F12", S.save(fig, c.out, "appendix", name))
        write_rows(c.out / "data" / f"{name}.csv", rows)
    dips = []
    for kind, key in (("raw", "val_ap"), ("ema", "ema_val_ap")):
        for arm in R.ARMS:
            for i, seed in enumerate(R.SEEDS):
                v = c.curves[arm][key][i]
                e = [k + 1 for k in range(10, 100) if v[k] < 0.16]
                if e:
                    dips.append(f"{R.SHORT[arm].lower()}, seed {seed}, {kind if kind == 'raw' else 'EMA'} weights, epochs {e[0]} to {e[-1]} (lowest {v[10:].min():.4f})")
    CAPTIONS["F12"] = (
        "Appendix. Validation AP per epoch for each seed separately (panels a to e: seeds 101, 202, 323, 432, 543) and all four arms; "
        "F12a raw weights, F12b EMA weights. Markers: the epoch selected on that run's own validation curve (hollow: raw, filled: EMA). "
        "Same axes in every panel; the y axis starts at 0.16, so the first epochs lie below it"
        + ((f", and so {'does this later stretch' if len(dips) == 1 else 'do these later stretches'}: {'; '.join(dips)}.") if dips else "."))


FIGS = dict(F1=F1, F2=F2, F3=F3, F4=F4, F5=F5, F6=F6, F7=F7, F8=F8, F9=F9, F10=F10, F11=F11, F12=F12)


# ============================================================================================ tables
def tex(sx: str) -> str:
    sx = (sx.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
          .replace("±", r"$\pm$").replace(">", r"$>$").replace("<", r"$<$"))
    sx = re.sub(r"(?<![\w.])-(?=\d)", r"$-$", sx)          # numeric signs as math minus and plus, not hyphens
    return re.sub(r"(?<![\w.])\+(?=\d)", r"$+$", sx)


TABLE_TITLES = {"tab:t1_per_seed": "Per-seed results", "tab:t2_mean_sd": "Mean and SD per arm", "tab:t3_paired": "Paired differences",
                "tab:t4_ablation_rule": "Ablation rule", "tab:t5_cost": "Cost per arm"}
TABLE_LABELS = {"T1": "tab:t1_per_seed", "T2": "tab:t2_mean_sd", "T3": "tab:t3_paired", "T4": "tab:t4_ablation_rule", "T5": "tab:t5_cost"}


def tex_refs(sx: str) -> str:
    """'Table T1' in a LaTeX caption becomes a cross-reference (the CSV and captions.md keep the plain ID)."""
    return re.sub(r"\bTable (T[1-5])\b", lambda m: rf"Table~\ref{{{TABLE_LABELS[m.group(1)]}}}", sx)


def hd(*lines: str) -> str:
    """Bold header cell on one or more lines. A nested tabular (core LaTeX) makes the row grow to fit, so the lines stay inside the
    cell; \\shortstack would rise above the rule of the table."""
    body = r"\\".join(tex(x) for x in lines)
    return rf"\textbf{{\begin{{tabular}}[c]{{@{{}}c@{{}}}}{body}\end{{tabular}}}}" if len(lines) > 1 else rf"\textbf{{{body}}}"


def latex_table(path: Path, caption: str, label: str, colspec: str, header: list[list[str]], body: list, note: str | None = None, colsep_pt: float = 4.5):
    """booktabs table (\\toprule, \\midrule, \\bottomrule; no vertical rules), caption above, 10 pt. Body entries are cell lists, or
    pre-formatted strings (group headings, rules) that are written as they are."""
    colspec = "@{}" + colspec.replace("|", "") + "@{}"                      # booktabs: no vertical rules, no padding at the outer edges
    pcols = [i for i, m in enumerate(re.findall(r"[lcr]|p\{[^}]*\}", colspec)) if m.startswith("p")]   # paragraph columns: ragged right
    L = [r"% generated by scripts/make_figures.py; needs \usepackage{booktabs}", r"\begin{table}[!htbp]", r"\centering", r"\fontsize{10}{12}\selectfont",
         rf"\setlength{{\tabcolsep}}{{{colsep_pt}pt}}",
         rf"\caption[{TABLE_TITLES[label]}]{{{tex_refs(tex(caption))}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    for h in header:
        L.append(" & ".join((r"\raggedright " if i in pcols else "") + x for i, x in enumerate(h)) + r" \tabularnewline")
    L.append(r"\midrule")
    for r in body:
        L.append(r if isinstance(r, str) else " & ".join((r"\raggedright " if i in pcols else "") + tex(str(x)) for i, x in enumerate(r)) + r" \tabularnewline")
    L += [r"\bottomrule", r"\end{tabular}"]
    if note:
        L += [r"\par\smallskip", rf"\parbox{{0.95\linewidth}}{{\fontsize{{9}}{{11}}\selectfont {tex(note)}}}"]
    L.append(r"\end{table}")
    R.write_text(path, "\n".join(L) + "\n")
    register("tables", [path])


def tables(c: Ctx):
    td = c.out / "tables"
    # ---- T1
    rows = []
    for arm in R.ARMS:
        for sd in R.SEEDS:
            r = c.res[(arm, sd)]
            rows.append(dict(arm=arm, name=R.NAME[arm], seed=sd, raw_epoch=r["raw_epoch"], raw_val_ap=r["raw_val"], raw_test_ap=r["raw_test"],
                             ema_epoch=r["ema_epoch"], ema_val_ap=r["ema_val"], ema_test_ap=r["ema_test"]))
    register("tables", [write_rows(td / "T1_per_seed_results.csv", rows)])
    hdr = [[hd("Arm"), hd("Seed"), hd("Raw", "epoch"), hd("Raw", "val AP"), hd("Raw", "test AP"), hd("EMA", "epoch"), hd("EMA", "val AP"), hd("EMA", "test AP")]]
    body = [[R.SHORT[r["arm"]], r["seed"], r["raw_epoch"], f4(r["raw_val_ap"]), f4(r["raw_test_ap"]), r["ema_epoch"], f4(r["ema_val_ap"]), f4(r["ema_test_ap"])] for r in rows]
    CAPTIONS["T1"] = ("Per-seed results of the four arms on ogbg-molpcba. Epochs are 1-based and selected on each weight type's own validation curve "
                      f"(best validation AP, first epoch on ties). Validation AP: macro over 128 tasks; test AP: macro over the {N_TEST_TASKS} test tasks "
                      "with both classes, evaluated once per weight type after training.")
    latex_table(td / "T1_per_seed_results.tex", CAPTIONS["T1"], "tab:t1_per_seed", "|l|r|r|r|r|r|r|r|", hdr, body)
    # ---- T2
    rows = []
    for arm in R.ARMS:
        d = dict(arm=arm, name=R.NAME[arm], params=R.PARAMS[arm], seeds=5)
        for k in ("raw_val", "raw_test", "ema_val", "ema_test"):
            v = np.array([c.res[(arm, sd)][k] for sd in R.SEEDS])
            d[f"{k}_mean"], d[f"{k}_sd"] = v.mean(), R.sample_sd(v)
        rows.append(d)
    register("tables", [write_rows(td / "T2_mean_sd.csv", rows)])
    hdr = [[hd("Arm"), hd("Parameters"), hd("Raw val AP"), hd("Raw test AP"), hd("EMA val AP"), hd("EMA test AP")]]
    body = [[R.SHORT[r["arm"]], f"{r['params']:,}"] + [f"{f4(r[k + '_mean'])} ± {f4(r[k + '_sd'])}" for k in ("raw_val", "raw_test", "ema_val", "ema_test")] for r in rows]
    CAPTIONS["T2"] = "Mean and sample SD (ddof 1) over the 5 seeds of each arm. AP definitions and checkpoint selection as in Table T1."
    latex_table(td / "T2_mean_sd.tex", CAPTIONS["T2"], "tab:t2_mean_sd", "|l|r|c|c|c|c|", hdr, body)
    # ---- T3
    rows, body = [], []
    for gi, comp in enumerate(COMPARATORS):
        if gi:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{PairHGT minus {tex(R.SHORT[comp])}}}}} \tabularnewline")
        for k in ("raw_val", "raw_test", "ema_val", "ema_test"):
            t = paired_stats(c, "PairHGT", comp, k)
            rows.append(dict(comparison=f"PairHGT minus {R.SHORT[comp]}", metric=METRICS[k], **{f"seed{sd}": t["d"][i] for i, sd in enumerate(R.SEEDS)},
                             mean=t["mean"], sd=t["sd"], ci95_lo=t["lo"], ci95_hi=t["hi"], t=t["t"], p=t["p"], seeds_positive=t["positive"], n=t["n"]))
            body.append([METRICS[k][0].upper() + METRICS[k][1:], ", ".join(f4(x, True) for x in t["d"]), f4(t["mean"], True), f4(t["sd"]),
                         f"{f4(t['lo'], True)} to {f4(t['hi'], True)}", f"{t['p']:.3f}", f"{t['positive']} of 5"])
    register("tables", [write_rows(td / "T3_paired_differences.csv", rows)])
    hdr = [[hd("Metric"), r"\textbf{Per-seed differences (seeds 101, 202, 323, 432, 543)}", hd("Mean"), hd("SD"), hd("95% t-interval"), hd("p"),
            hd("Seeds", "> 0")]]
    CAPTIONS["T3"] = ("Paired differences over the 5 seeds (PairHGT minus the named arm; positive favours PairHGT). SD: sample SD (ddof 1) of "
                      "the differences; 95% t-interval and p: paired t-test, df 4, two-sided; last column: number of seeds with a positive difference.")
    latex_table(td / "T3_paired_differences.tex", CAPTIONS["T3"], "tab:t3_paired", "|l|p{3.6cm}|r|r|c|r|c|", hdr, body)
    # ---- T4
    margin, src = ablation_margin(c)
    rows, body = [], []
    for comp, comp_name in (("A_nogate_notrip", "value gate"), ("A_gateonly_nobias", "pair bias")):
        lr_ = paired_stats(c, "PairHGT", comp, "raw_val")["mean"]
        le_ = paired_stats(c, "PairHGT", comp, "ema_val")["mean"]
        ok_r, ok_e = lr_ >= margin, le_ >= margin
        verdict = (f"rule met: the {comp_name} is kept" if ok_r and ok_e else
                   f"rule not met: the validation data do not show that the {comp_name} is needed")
        rows.append(dict(ablation=R.NAME[comp], component_tested=comp_name, raw_val_lead=lr_, ema_val_lead=le_, margin=margin, raw_rule_met=ok_r,
                         ema_rule_met=ok_e, verdict=verdict, margin_source=src,
                         raw_test_lead_for_information=paired_stats(c, "PairHGT", comp, "raw_test")["mean"],
                         ema_test_lead_for_information=paired_stats(c, "PairHGT", comp, "ema_test")["mean"]))
        body.append([R.SHORT[comp], comp_name, f4(lr_, True), f4(le_, True), f"{margin:.4f}", "yes" if ok_r else "no", "yes" if ok_e else "no",
                     verdict[0].upper() + verdict[1:]])
    c.t4 = rows
    register("tables", [write_rows(td / "T4_ablation_rule.csv", rows)])
    hdr = [[hd("Ablation"), hd("Component"), hd("Raw val", "lead"), hd("EMA val", "lead"), hd("Margin"), hd("Raw", "met"), hd("EMA", "met"),
            r"\textbf{Verdict}"]]
    CAPTIONS["T4"] = ("Pre-registered ablation rule: a component is kept only if PairHGT leads the ablation by at least the margin in validation AP "
                      "on both raw and EMA weights (mean over the 5 matched seeds). Leads are PairHGT minus the ablation. Test results do not "
                      "enter the rule.")
    latex_table(td / "T4_ablation_rule.tex", CAPTIONS["T4"], "tab:t4_ablation_rule", "|l|l|r|r|r|c|c|p{3.2cm}|", hdr, body,
                note=f"Margin source: {src}.")
    # ---- T5
    rows, body = [], []
    gps = None
    inf_path = c.out / "data" / "inference_time.json"          # measured after the runs by scripts/measure_inference.py (validation split only)
    inf = json.loads(inf_path.read_text()) if inf_path.exists() else None
    for arm in R.F3_ORDER:
        tr = np.array([np.median(c.curves[arm]["train_seconds"][i]) for i in range(5)])
        ev = np.array([np.median(c.curves[arm]["eval_seconds"][i]) for i in range(5)])
        hrs = np.array([np.nansum(c.curves[arm]["seconds"][i]) / 3600 for i in range(5)])
        gpus = sorted({c.runs[(arm, sd)].prog["env"]["gpu"] for sd in R.SEEDS} | {r["gpu"] for sd in R.SEEDS for r in c.runs[(arm, sd)].prog["resumes"]})
        d = dict(arm=arm, name=R.NAME[arm], params=R.PARAMS[arm], train_s_per_epoch=tr.mean(), train_s_sd=R.sample_sd(tr), validation_s_per_epoch=ev.mean(),
                 validation_s_sd=R.sample_sd(ev), total_s_per_epoch=(tr + ev).mean(), hours_per_seed=hrs.mean(), hours_per_seed_sd=R.sample_sd(hrs),
                 gpu_hours_5_seeds=hrs.sum(), gpu="; ".join(gpus))
        if inf:
            v = inf["arms"][arm]
            d.update(inference_forward_s_per_validation_pass=v["forward_s_per_pass"], inference_forward_ms_per_molecule=v["forward_ms_per_molecule"],
                     inference_end_to_end_s_per_validation_pass=v["end_to_end_s_per_pass"], inference_latency_bs1_ms_median=v["latency_bs1_ms_median"],
                     inference_latency_bs1_ms_p95=v["latency_bs1_ms_p95"])
        else:
            d.update(inference_time="not recorded (validation time covers raw and EMA passes)")
        if arm == "GPS_ema":
            gps = d
        rows.append(d)
    for d in rows:
        same = d["gpu"] == gps["gpu"] and len(d["gpu"].split("; ")) == 1
        d["ratio_total_time_to_gps"] = d["total_s_per_epoch"] / gps["total_s_per_epoch"] if same else float("nan")
        d["ratio_params_to_gps"] = d["params"] / gps["params"]
    total_h = sum(d["gpu_hours_5_seeds"] for d in rows)
    c.t5 = dict(rows=rows, total_h=total_h)
    register("tables", [write_rows(td / "T5_cost.csv", rows + [dict(arm="all", name="all 20 runs", gpu_hours_5_seeds=total_h)])])
    for d in rows:
        body.append([R.SHORT[d["arm"]], f"{d['params']:,}", f"{d['train_s_per_epoch']:.1f}", f"{d['validation_s_per_epoch']:.1f}",
                     f"{d['hours_per_seed']:.2f}", f"{d['gpu_hours_5_seeds']:.1f}", f"{d['ratio_total_time_to_gps']:.2f}"]
                    + ([f"{d['inference_forward_s_per_validation_pass']:.1f}", f"{d['inference_latency_bs1_ms_median']:.1f}"] if inf else []))
    ncol = 9 if inf else 7
    assert len({d["gpu"] for d in rows}) == 1 and "; " not in rows[0]["gpu"], "T5 names one GPU in its caption: all runs must share it"
    body += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{All 20 runs}} & {total_h:.1f} & \multicolumn{{{ncol - 6}}}{{l}}{{}} \tabularnewline"]
    hdr = [[hd("Arm"), hd("Parameters"), hd("Train", "s/epoch"), hd("Val", "s/epoch"), hd("Hours", "per seed"), hd("GPU h", "(5 seeds)"),
            hd("Time", "ratio")] + ([hd("Infer.", "s/pass"), hd("Latency", "ms")] if inf else [])]
    CAPTIONS["T5"] = ("Cost per arm. Seconds per epoch: median over the 100 epochs of each run, mean over the 5 seeds; validation time covers one "
                      "pass with the raw and one with the EMA weights (43,793 molecules each). Hours per seed: sum of all 100 epoch times. Time "
                      "ratio: training plus validation seconds per epoch relative to GPS + EMA, computed only because every run used the same GPU model. Every run and every timing used one " + rows[0]["gpu"] + ". "
                      + ("Inference (measured after the runs with scripts/measure_inference.py, seed 101 raw weights, validation split only, TF32 as in "
                         "training): model forward time for one pass over the 43,793 validation molecules in batches of 512 with the batches already on the GPU, "
                         "and the median latency for one molecule at a time. " if inf else "Inference time alone was not recorded. ")
                      + "All runs had the GPU to themselves (one GPU job at a time); other operating conditions that can change epoch times (power limit, "
                        "a concurrent CPU job during the first runs, one cooler pause) are listed in environment/environment.md, and the medians limit their effect.")
    latex_table(td / "T5_cost.tex", CAPTIONS["T5"], "tab:t5_cost", "|l|r|r|r|r|r|r|" + ("r|r|" if inf else ""), hdr, body, colsep_pt=3.5)
    # ---- T6 (CSV only)
    rows = []
    lab = c.heavy["labels"]
    for t in range(128):
        d = dict(task_index=t, task=c.names[t], test_labelled=int(lab["n_lab"][t]), test_positives=int(lab["n_pos"][t]), test_positive_rate=lab["pos_rate"][t],
                 in_test_macro=bool(c.both[t]))
        for arm in R.ARMS:
            for kind in ("raw", "ema"):
                A = c.heavy["tap"][(arm, kind)][:, t]
                d[f"{arm}_{kind}_test_ap_mean"] = np.nanmean(A) if c.both[t] else float("nan")
                d[f"{arm}_{kind}_test_ap_sd"] = R.sample_sd(A) if c.both[t] else float("nan")
        for arm in MAIN:
            U = c.heavy["tauc"][(arm, "ema")][:, t]
            d[f"{arm}_ema_test_rocauc_mean"] = np.nanmean(U) if c.both[t] else float("nan")
        if c.both[t]:
            g = c.f8["G"][:, t]
            d.update(gain_ema_mean=g.mean(), gain_ema_min=g.min(), gain_ema_max=g.max(), gain_ema_seeds_positive=int((g > 0).sum()))
        rows.append(d)
    register("tables", [write_rows(td / "T6_per_task_metrics.csv", rows)])
    CAPTIONS["T6"] = ("Per-task test metrics (CSV only): labelled molecules and positive rate per task in the test split, AP of every arm and weight "
                      "type (mean and sample SD over the 5 seeds), ROC-AUC of the two main arms with EMA weights, and the per-task gain of F8 (PairHGT "
                      "minus GPS + EMA, EMA weights). Exploratory analysis.")


def ablation_margin(c: Ctx) -> tuple[float, str]:
    for arm in R.ARMS:
        txt = (c.base / "outputs" / f"gps_conf_{arm}_ep100_molpcba" / "prereg.json").read_text()
        m = re.search(r'"ablation_rule_margin"\s*:\s*([0-9.eE+-]+)', txt, re.I)
        if m:
            return float(m.group(1)), f"prereg.json of {arm}"
    from pair_channel import find_notebook
    nb = find_notebook(c.base, None)
    src = "".join("".join(cell.get("source", [])) for cell in json.loads(nb.read_text())["cells"] if cell.get("cell_type") == "code")
    m = re.search(r"^ABLATION_RULE_MARGIN\s*=\s*([0-9.eE+-]+)", src, re.M)
    if not m:
        raise SystemExit("ABLATION_RULE_MARGIN not found in prereg.json or the notebook")
    vers = re.search(r'^NOTEBOOK_VERSION\s*=\s*"([^"]+)"', src, re.M)
    return float(m.group(1)), (f"ABLATION_RULE_MARGIN in the settings cell of the notebook (version {vers.group(1) if vers else 'unknown'}, which "
                               "prereg.json freezes); prereg.json itself does not contain the margin")


# ============================================================================================ captions, sheet, readme, zip
BANNED = ("novel", "delve", "leverage", "showcase", "seamless", "robust", "comprehensive", "crucial", "notably", "significant")


def check_text(txt: str, where: str):
    bad = [ch for ch in ("–", "—") if ch in txt]
    words = [w for w in BANNED if re.search(rf"\b{w}", txt, re.I)]
    if bad or words:
        raise SystemExit(f"writing rule broken in {where}: dashes {bad}, words {words}")


def write_captions(c: Ctx):
    titles = dict(F0="Architecture of PairHGT", F1="Validation curves", F2="Paired differences", F3="Ablation: test AP of the four arms", F4="Training dynamics",
                  F5="Effect of the weight average (EMA)", F6="Ranking quality (exploratory)", F7="Calibration (exploratory)",
                  F8="Per-task gain (exploratory)", F9="Pair channel of PairHGT (exploratory)", F9b="Pair channel per head (appendix)",
                  F9c="Seed-to-seed SD of the pair channel (appendix)", F10="Cost", F11="Seeds needed (planning)", F12="Validation curves per seed (appendix)",
                  T1="Per-seed results", T2="Mean and SD per arm", T3="Paired differences", T4="Ablation rule", T5="Cost", T6="Per-task metrics")
    L = ["# Caption drafts", "", "Figures and tables of the PairHGT confirmatory runs on ogbg-molpcba (4 arms, 5 seeds each). Written by "
         "`scripts/make_figures.py`; every number comes from data/ and tables/. Figure files: report/ (thesis), slides/ (defense), appendix/.", ""]
    cfg = R.prereg(c.base, "PairHGT")["frozen"]["config"]                 # F0 caption: every number from the frozen configuration
    d, pe, dp, L_, H, T, smax = (cfg[k] for k in ("dim_hidden", "rwse_dim", "pair_dim", "layers", "n_heads", "num_tasks", "spd_max"))
    f0 = json.loads((c.out / "data" / "F0_architecture_check.json").read_text()) if (c.out / "data" / "F0_architecture_check.json").exists() else None
    CAPTIONS["F0"] = (
        "Architecture of PairHGT, drawn from the model code of the confirmatory notebook and the frozen configuration in prereg.json. "
        f"(a) Input encoders and readout. Atoms: the OGB AtomEncoder ({d - pe} dimensions) concatenated with a linear encoding ({pe} dimensions) of "
        f"the batch-normalised return probabilities of random walks of 1 to {cfg['rwse_steps']} steps (RWSE). Bonds: the OGB BondEncoder ({d}). "
        f"Atom pairs: every pair (i, j) of a molecule gets an embedding ({dp} dimensions) of its shortest-path distance (0 to {smax} bonds, or "
        f"more than {smax} or not connected: {smax + 2} buckets), plus a {dp}-dimensional bond embedding if i and j are bonded. After {L_} layers "
        f"the atom vectors are averaged and a linear layer gives the {T} task logits (sigmoid; binary cross-entropy over the labelled entries). "
        f"(b) One layer. Gray: the GPS layer of the baseline, with a local GatedGCN branch on the bonds and a global multi-head attention branch "
        f"over all atoms ({H} heads of width d_h = {d // H}), each followed by batch normalisation (BN), and a feed-forward network (FFN) on "
        "their sum. Blue: the pair channel, which GPS + EMA does not have. It adds the pair bias b_ij = W_b LN(p_ij) to the attention score of "
        "each head before the softmax, and multiplies each attention weight alpha_ij, after the softmax and the attention dropout, by the "
        "value gate gamma_ij = sigmoid(W_g LN(p_ij)), which starts at sigmoid(2) = 0.88 and is not renormalised. The scores s_ij of the "
        f"{H} heads are written back into the pair vector (W_s), followed by a pair feed-forward network (FFN_p); both steps are residual with "
        f"dropout {cfg['pair_dropout']:g}, and padded cells stay 0. Markers as in the result figures: the arm Gate only (green diamond) has no "
        "pair bias; the arm Gate fixed at 1 (orange triangle) has no value gate. Dropout "
        f"{cfg['dropout']:g} on the node path and {cfg['attn_dropout']:g} on the attention weights; LN: layer normalisation. Parameters: "
        f"{R.PARAMS['GPS_ema']:,} (GPS + EMA), {R.PARAMS['PairHGT']:,} (PairHGT) and {R.PARAMS['A_nogate_notrip']:,} (each ablation)"
        + ("; the counts implied by the drawn dimensions equal these (architecture/verification.md)." if f0 and f0.get("all_pass") else "."))
    for k in ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F9b", "F9c", "F10", "F11", "F12", "T1", "T2", "T3", "T4", "T5", "T6"):
        if k in CAPTIONS:
            L += [f"## {k}. {titles[k]}", "", CAPTIONS[k], ""]
    L += ["## Notes for the text", ""]
    t4 = {r["component_tested"]: r for r in c.t4}
    L += [f"* Ablation rule (T4): PairHGT leads gate fixed at 1 by {f4(t4['value gate']['raw_val_lead'], True)} (raw) and "
          f"{f4(t4['value gate']['ema_val_lead'], True)} (EMA) validation AP, and gate only by {f4(t4['pair bias']['raw_val_lead'], True)} (raw) and "
          f"{f4(t4['pair bias']['ema_val_lead'], True)} (EMA). The margin is {t4['value gate']['margin']:.3f}, so the pre-registered rule is not met for "
          "either component. PairHGT is ahead of both ablations on test AP, but the rule is defined on validation AP, and the test results must not "
          "be used to overturn it.",
          f"* Test AP is the macro AP over {N_TEST_TASKS} tasks: one task has only one class in the test split, and the official OGB rule leaves it out. "
          "Validation AP uses all 128 tasks.",
          "* The paired intervals in this thesis use the full-precision per-seed values (verification.md, check 3).", ""]
    # ---- data note: runs with a training instability after the warm-up (computed from the per-epoch gradient norms of progress.json)
    late = {}
    for (arm, sd), run in c.runs.items():
        gx = R.nanify(run.hist["grad_norm_max"])
        idx = np.where(gx[5:] > 5)[0] + 5                       # epochs after the 5 warm-up epochs with a gradient norm above 5 (before clipping)
        late[(arm, sd)] = (idx, gx)
    unstable = sorted(k for k, (idx, _) in late.items() if len(idx) >= 10)
    others_max = max(len(idx) for k, (idx, _) in late.items() if k not in unstable)
    for arm, sd in unstable:
        idx, gx = late[(arm, sd)]
        run = c.runs[(arm, sd)]
        ev = R.nanify(run.hist["ema_val_ap"])
        on = int(idx[0])                                         # 0-based index of the first epoch after the warm-up with a norm above 5
        pk = int(np.nanargmax(ev[5:on])) + 5                      # best EMA validation AP between the warm-up and that epoch
        lo = int(np.nanargmin(ev[pk:on + 10])) + pk
        sel_other = [c.runs[k].final("raw")["epoch_1based"] for k in c.runs if k != (arm, sd)]
        rest = [s for s in R.SEEDS if s != sd]
        lead = {kind: float(np.mean([c.runs[("PairHGT", s)].final(kind)["val_ap"] - c.runs[(arm, s)].final(kind)["val_ap"] for s in rest])) for kind in ("raw", "ema")}
        lead_all = {kind: float(np.mean([c.runs[("PairHGT", s)].final(kind)["val_ap"] - c.runs[(arm, s)].final(kind)["val_ap"] for s in R.SEEDS])) for kind in ("raw", "ema")}
        margin = t4["value gate"]["margin"]
        same = (lead["raw"] >= margin and lead["ema"] >= margin) == (lead_all["raw"] >= margin and lead_all["ema"] >= margin)
        L += [f"* One run had a training instability: {R.NAME[arm]}, seed {sd}. From epoch {on + 1} on, the largest gradient norm of an epoch (before "
              f"clipping at 1.0) exceeded 5 in {len(idx)} of the remaining {len(gx) - on} epochs, with a maximum of {np.nanmax(gx):.0f}; between the "
              f"warm-up and epoch {on} it was at most {np.nanmax(gx[5:on]):.1f}. Its EMA validation AP fell from {ev[pk]:.3f} (epoch {pk + 1}) to "
              f"{ev[lo]:.3f} (epoch {lo + 1}) and recovered over the following epochs; no step was skipped (no non-finite loss or gradient). "
              f"Its raw checkpoint was selected at epoch {run.final('raw')['epoch_1based']} (the other 19 runs: epochs {min(sel_other)} to {max(sel_other)}). "
              f"No other run has more than {others_max} epochs with a gradient norm above 5 after the warm-up. Under the pre-registered protocol the "
              f"seed is kept. Exploratory, for information only: without this seed, PairHGT's validation lead over {R.SHORT[arm].lower()} would be "
              f"{lead['raw']:+.4f} (raw) and {lead['ema']:+.4f} (EMA) instead of {lead_all['raw']:+.4f} and {lead_all['ema']:+.4f}; the outcome of the "
              f"ablation rule would be {'the same' if same else 'different'}. One unstable seed out of five is not evidence about the value gate.", ""]
    txt = "\n".join(L)
    check_text(txt, "captions.md")
    R.write_text(c.out / "captions.md", txt)


def contact_sheet(c: Ctx):
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.image as mpimg
    S.setup("report")
    pngs = sorted((c.out / "report").glob("F*.png"), key=lambda p: int(re.match(r"F(\d+)", p.name).group(1))) + \
        sorted((c.out / "appendix").glob("F*.png"))
    path = c.out / "contact_sheet.pdf"
    with PdfPages(path) as pdf:
        for p in pngs:
            img = mpimg.imread(p)
            fig = plt.figure(figsize=(8.27, 11.69))
            fid = p.stem.split("_")[0]
            fig.text(0.07, 0.95, f"{fid}   ({p.parent.name}/{p.name})", fontsize=11, fontweight="bold", va="top")
            h, w = img.shape[:2]
            width_in = min(6.3, w / 300)
            aw = width_in / 8.27
            ah = aw * (h / w) * (8.27 / 11.69)
            if ah > 0.82:
                ah = 0.82
                aw = ah * (w / h) * (11.69 / 8.27)
            ax = fig.add_axes([(1 - aw) / 2, 0.92 - ah, aw, ah])
            ax.imshow(img, interpolation="lanczos")
            ax.axis("off")
            pdf.savefig(fig, dpi=200)                   # a review sheet: 200 dpi keeps it small (the figures themselves are in report/)
            plt.close(fig)
    register("sheet", [path])
    return path


def write_readme(c: Ctx):
    py = "python"
    idx = [
        ("F0", "report/F0_pairhgt_architecture", "architecture of PairHGT: encoders, layer stack, readout; one layer with the pair channel (TikZ, architecture/)"),
        ("F1", "report/F1_validation_curves", "validation AP per epoch, GPS + EMA vs PairHGT, raw and EMA weights"),
        ("F2", "report/F2_paired_differences", "per-seed paired differences, mean and 95% t-interval, against the three comparators"),
        ("F3", "report/F3_ablation_test_ap", "test AP of the four arms with seed lines, raw and EMA"),
        ("F4", "report/F4_training_dynamics", "training loss, validation loss and learning rate"),
        ("F5", "report/F5_ema_effect", "EMA minus raw validation AP per epoch and test AP per seed"),
        ("F6", "report/F6_roc_pr", "ROC and precision-recall curves, micro and macro (exploratory)"),
        ("F7", "report/F7_calibration", "reliability diagram and predicted-probability histograms (exploratory)"),
        ("F8", "report/F8_per_task_gain", "per-task gain of PairHGT over GPS + EMA (exploratory)"),
        ("F9", "report/F9_pair_channel", "mean value gate and attention bias per layer and distance (exploratory)"),
        ("F9b", "appendix/F9b_pair_channel_per_head", "F9 per head"),
        ("F9c", "appendix/F9c_pair_channel_seed_sd", "seed-to-seed SD of F9"),
        ("F10", "report/F10_cost", "test AP vs parameters with published points; minutes per epoch"),
        ("F11", "report/F11_power", "smallest detectable difference vs number of seeds"),
        ("F12", "appendix/F12a_..., F12b_...", "validation curves per seed for all four arms, raw and EMA"),
        ("F13", "not made", "no exploratory gps_tune_* runs exist on this machine"),
    ]
    L = ["# Thesis figures: PairHGT on ogbg-molpcba", "",
         "Figures, tables, captions and the environment record for Chapter 4 (4 arms x 5 seeds, 100 epochs, protocol v2 \"test once\").",
         "Everything here is computed from the saved run files; nothing in the run folders, the notebook, prereg.json or the data cache "
         "was changed, and no model was trained or evaluated on the test split again.", "",
         "## Rebuild", "", "Run from this folder with the training environment's Python, in this order. The LaTeX steps (make_architecture, "
         "compile_tables, make_manuscript) need Tectonic (here <home>/miniconda3/envs/latex/bin/tectonic, passed with `--tectonic`), and "
         "several steps use poppler-utils (pdftoppm, pdfinfo, pdffonts, pdftocairo, pdftotext).", "", "```",
         f"{py} scripts/verify.py --base <base>         # inventory and checks -> verification.md (exit 1 = do not plot)",
         f"{py} scripts/collect_env.py --base <base>    # environment/ (hardware, software, run records, setup_table.tex)",
         f"{py} scripts/collect_env.py --base <base> --setup-table-only   # only environment/setup_table.tex, from the saved environment.json",
         f"{py} scripts/make_architecture.py --base <base>   # F0 from architecture/*.tex (Tectonic), checked against code, config and parameter counts",
         f"{py} scripts/measure_inference.py --base <base>   # optional, GPU alone: inference time (validation split only) -> data/inference_time.json, used by T5",
         f"{py} scripts/make_figures.py --base <base> --no-zip   # report/, slides/, appendix/, data/, tables/, captions.md, contact_sheet.pdf",
         f"{py} scripts/audit.py --base <base>             # independent recomputation of every number -> audit.md, data/audit.json",
         f"{py} scripts/compile_tables.py   # compiles every .tex table with Tectonic (<home>/miniconda3/envs/latex/bin/tectonic) -> tables/compiled/",
         f"{py} scripts/make_manuscript.py   # manuscript/: LaTeX skeleton with every figure and table, compiled with Tectonic, pages checked",
         f"{py} scripts/check_outputs.py     # format check of every file: fonts embedded, 600 dpi at print size, widths, SVG text -> format_check.md",
         f"{py} scripts/make_figures.py --base <base> --zip-only   # the zip, last", "```", "",
         "`<base>` is the folder that holds `checkpoints/gps_conf_*_ep100_molpcba` (here `<home>/thesis/outputs/pairhgt`); without "
         "`--base` the scripts search the usual places. verify.py check 5 rebuilds the PairHGT EMA models from the notebook's class "
         "definitions (scripts/pair_channel.py, GPU if available, validation molecules only) and also writes the F9 data "
         "(data/F9_pair_channel_raw.npz); it is skipped when its result exists (`--rerun-check5` forces it). make_figures.py refuses to "
         "run unless verification passed. `--cache DIR` keeps the per-task metrics between runs.", "",
         "## Figure index", "", "| ID | File (.pdf and .png) | Content |", "|---|---|---|", *[f"| {a} | {b} | {d} |" for a, b, d in idx], "",
         "Each figure comes as .pdf (vector, fonts embedded; only the colour bars of the heat maps are embedded as 600-dpi images), .png "
         "(600 dpi at print size, rasterised from the PDF) and .svg (vector, text kept as text; in F0's SVG the text is outlines, so edit "
         "architecture/F0_pairhgt_architecture.tex instead). format_check.md checks every file. Slide versions "
         "of F0 to F11 are in slides/ (same names; PNG at 300 dpi for a 16:9 slide). Every plotted number is in data/<figure>.csv.", "",
         "## Design", "",
         "The figures follow the conventions of ICML, ICLR and NeurIPS papers: one encoding per arm in every figure, colour-blind-safe colours "
         "that are also told apart by line style and marker, panel letters (a), (b), ..., light grids only where values are read, no titles "
         "inside the plots (the caption says what is shown), and text sizes fixed for the printed size.", "",
         "| Arm | Colour (Okabe and Ito) | Line | Marker |", "|---|---|---|---|",
         *[f"| {R.SHORT[a]} | {S.ENC[a]['color']} | {dict(zip(['-', '--', ':', '-.'], ['solid', 'dashed', 'dotted', 'dash-dot']))[S.ENC[a]['ls']]} | "
           f"{ {'o': 'circle', 's': 'square', '^': 'triangle', 'D': 'diamond'}[S.ENC[a]['marker']]} |"
           for a in ("GPS_ema", "PairHGT", "A_nogate_notrip", "A_gateonly_nobias")], "",
         "* Raw weights: hollow markers; EMA weights: filled markers. Shaded bands are drawn in the colour of their arm.",
         "* Heat maps: sequential values (value gate, seed SD) in light to dark blue (Blues); signed values (attention bias) in purple to orange "
         "(PuOr), centred on 0. The number in each cell is printed in black or white, whichever contrasts with the cell.",
         "* F0: gray for the GPS layer, Okabe and Ito blue for the pair channel that only PairHGT has; the ablation markers repeat the green "
         "diamond and orange triangle of the plots.",
         f"* Text: {S.FONT} (as the body text of a Times thesis), 8 pt for labels and 7 pt for ticks and legends in the report figures; 16 to 20 pt "
         "on slides. F0 uses TeX Gyre Termes (a Times clone) at the same sizes. Log axes are labelled with powers of ten.",
         "* Size: full width 6.3 in (16.0 cm), half width 3.1 in; F0 is 15.7 cm wide. Include every figure at 100% (no scaling), then the "
         "printed text has the sizes above. The PNG files have exactly that size at 600 dpi.",
         "* Editable sources: scripts/make_figures.py and scripts/style.py (plots), architecture/F0_pairhgt_architecture.tex (diagram), "
         "data/*.csv (every plotted number), and the .svg files (open in Inkscape or Illustrator; text stays text).", "",
         "## Tables", "", "T1 per-seed results, T2 mean and SD, T3 paired differences, T4 ablation rule, T5 cost (CSV and LaTeX), "
         "T6 per-task metrics (CSV only), and environment/setup_table.tex. The LaTeX tables use booktabs (`\\usepackage{booktabs}`): rules "
         "only at the top, below the header and at the bottom, no vertical rules, caption above the table, 10 pt. tables/compiled/ holds each "
         "table compiled with Tectonic (PDF and PNG preview) and compile_report.md with the width check against a 16 cm text width.", "",
         "## Manuscript skeleton", "",
         "manuscript/main.tex places every figure and table in a thesis-like document (A4, 2.5 cm margins, text width 16 cm, Times) with "
         "captions, labels and cross-references; manuscript/main.pdf is the compiled result, and manuscript/integration_report.md lists the checks "
         "(no undefined reference, no overfull box, every figure at 100%, fonts embedded). To use it in the thesis template, copy the figure "
         "environments of manuscript/chapters/*.tex and the \\input lines of the tables; the text there is a placeholder.", "",
         "## For GitHub", "",
         "The folder is self-contained: unzip it, then commit thesis_figures/ as it is. No file is larger than 5 MB (checked by "
         "check_outputs.py), so Git LFS is not needed. Paths, user name and host are replaced by <home>, <user> and <host> in every text file.", "",
         "## Notes", "",
         "* F13 (exploratory phase) is not made: there are no `gps_tune_*` run folders on this machine (exploratory/NOTE.md).",
         (f"* Font: {S.FONT} in the plots, embedded in every PDF as TrueType (Type 42); F0: TeX Gyre Termes (newtx), embedded." + (" Times New Roman was installed for this user from Microsoft's core-fonts package (times32.exe) into "
          "<home>/.local/share/fonts." if S.FONT == "Times New Roman" else " Times New Roman was not available, so STIX (a Times-like serif) was used.")),
         "* audit.md: an independent second check (scripts/audit.py shares no code with the figure scripts) recomputes every number of the tables and "
         "figure data files from progress.json and the saved logits.",
         f"* Test AP is the macro AP over {N_TEST_TASKS} tasks (one task has a single class in the test split); validation AP over 128.",
         "* The paired intervals use full-precision per-seed values; two interval ends differ by 1 in the 4th decimal from the task's table, "
         "which was computed from rounded values (verification.md).",
         "* The ablation margin (0.002) is defined in the notebook's settings cell, not in prereg.json (T4 note).",
         "* Operating conditions during the runs (power limit, fan, cooler, concurrent CPU job) are in environment/environment.md; "
         "environment/ also holds pip_freeze.txt, conda_list.txt, nvidia_smi.txt and setup_table.tex.", ""]
    txt = "\n".join(L)
    check_text(txt, "README.md")
    R.write_text(c.out / "README.md", txt)
    R.write_text(c.out / "exploratory" / "NOTE.md", "# F13 not made\n\nNo exploratory `gps_tune_*` run folders exist under `checkpoints/` on this "
                 "machine (see the inventory in verification.md), so the exploratory-phase figure F13 could not be made.\n")


def make_zip(c: Ctx) -> Path:
    zp = c.base / "thesis_figures_pairhgt_molpcba.zip"
    tmp = zp.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(c.out.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                z.write(p, Path("thesis_figures") / p.relative_to(c.out))
    tmp.replace(zp)
    return zp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--cache")
    ap.add_argument("--only", help="comma-separated figure IDs (tables, captions and the zip are then skipped)")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--zip-only", action="store_true", help="only rebuild the zip from the current folder")
    a = ap.parse_args()
    base = R.find_base(a.base)
    t0 = time.time()
    if a.zip_only:                                   # the zip of the folder as it is now (after audit.py and compile_tables.py)
        class _Z:
            pass
        z = _Z(); z.base, z.out = base, base / "thesis_figures"
        zp = make_zip(z)
        print("zip:", zp, f"{zp.stat().st_size / 2**20:.1f} MB")
        return 0
    c = load_context(base, Path(a.cache) if a.cache else None)
    only = [x.strip() for x in a.only.split(",")] if a.only else list(FIGS)
    for fid in only:
        for mode in ("report", "slide"):
            if fid == "F12" and mode == "slide":
                continue
            FIGS[fid](c, mode)
        print(f"{fid} done ({time.time() - t0:.0f} s)", flush=True)
    if a.only:
        return 0
    tables(c)
    write_captions(c)
    write_readme(c)
    contact_sheet(c)
    if not a.no_zip:
        zp = make_zip(c)
        print("zip:", zp, f"{zp.stat().st_size / 2**20:.1f} MB")
    print(f"all done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
