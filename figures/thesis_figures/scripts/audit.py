"""Independent audit of thesis_figures/: every number in the tables and figure data files, recomputed from the raw run files.

Written 2026-11-22 as a second, independent check. It shares NO code with runs.py, make_figures.py or verify.py: it reads
progress.json and the saved logits (best_preds.npz, best_ema_preds.npz) directly and recomputes with numpy, scipy and
scikit-learn. Every comparison is listed in audit.md / data/audit.json with the number of values compared and the largest
difference. Read only: nothing in the run folders is changed; the test split is only read from the saved logits.

usage: python audit.py --base BASE
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ARMS = ["GPS_ema", "PairHGT", "A_nogate_notrip", "A_gateonly_nobias"]
SEEDS = [101, 202, 323, 432, 543]
SHORT = {"GPS_ema": "GPS + EMA", "PairHGT": "PairHGT", "A_nogate_notrip": "Gate fixed at 1", "A_gateonly_nobias": "Gate only"}
METRICS = {"raw_val": "raw validation AP", "raw_test": "raw test AP", "ema_val": "EMA validation AP", "ema_test": "EMA test AP"}
LIT = {"GraphGPS": (0.2907, 0.0028, 9.7e6), "PDF": (0.3031, None, 3.8e6), "PAS": (0.3012, None, 5.6e6), "GINE+bot": (0.2994, None, 5.5e6),
       "CRaWl": (0.2986, None, 6.1e6), "GatedGCN+": (0.2981, None, 6.0e6)}       # the prompt's literature table
BANNED = ["novel", "delve", "leverage", "showcase", "seamless", "robust", "comprehensive", "crucial", "notably"]


class Audit:
    def __init__(self):
        self.rows = []

    def cmp(self, item, got, want, tol=1e-9):
        """got: values from the files; want: independently recomputed. NaN must match NaN."""
        g, w = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
        assert g.shape == w.shape, (item, g.shape, w.shape)
        nan_ok = bool(np.array_equal(np.isnan(g), np.isnan(w)))
        m = ~np.isnan(g) & ~np.isnan(w)
        d = float(np.max(np.abs(g[m] - w[m]))) if m.any() else 0.0
        ok = nan_ok and bool(np.all(np.abs(g[m] - w[m]) <= tol + 1e-9 * np.abs(w[m])))   # files keep 10 significant digits
        self.rows.append(dict(item=item, n=int(g.size), max_abs_diff=d, tol=tol, ok=ok))
        if not ok:
            print(f"  MISMATCH {item}: max diff {d:.3g} (tol {tol:g}), NaN pattern equal {nan_ok}")
        return ok

    def flag(self, item, ok, note=""):
        self.rows.append(dict(item=item, n=1, max_abs_diff=0.0 if ok else float("nan"), tol=0, ok=bool(ok), note=note))
        if not ok:
            print(f"  FAIL {item}: {note}")
        return ok


def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    return float("nan") if x in ("", None) else float(x)


def paired(d):
    d = np.asarray(d, float); n = d.size; m = d.mean(); sd = d.std(ddof=1); se = sd / math.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1); t = m / se
    return dict(mean=m, sd=sd, lo=m - tq * se, hi=m + tq * se, t=t, p=2 * stats.t.sf(abs(t), n - 1), pos=int((d > 0).sum()), n=n)


def macro_ap_tasks(y, s):
    out = np.full(y.shape[1], np.nan)
    for t in range(y.shape[1]):
        yt = y[:, t]; lab = ~np.isnan(yt)
        if (yt[lab] == 1).any() and (yt[lab] == 0).any():
            out[t] = average_precision_score(yt[lab], s[lab, t])
    return out


def power_paired(delta, sd, n, alpha=0.05):
    df = n - 1; tc = stats.t.ppf(1 - alpha / 2, df); nc = delta / (sd / math.sqrt(n))
    p = 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
    return 1.0 if p != p else float(p)


def detectable(sd, n, power=0.8):
    lo, hi = 0.0, 50 * sd
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if power_paired(mid, sd, n) < power else (lo, mid)
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(Path.home() / "thesis" / "outputs" / "pairhgt"))
    a = ap.parse_args()
    base = Path(a.base)
    TF = base / "thesis_figures"
    A = Audit()
    t0 = time.time()

    # ------------------------------------------------------------------ raw run files
    P, NPZ = {}, {}
    for arm in ARMS:
        for s in SEEDS:
            d = base / "checkpoints" / f"gps_conf_{arm}_ep100_molpcba" / f"seed{s}"
            P[(arm, s)] = json.loads((d / "progress.json").read_text())
            for kind, fn in (("raw", "best_preds.npz"), ("ema", "best_ema_preds.npz")):
                with np.load(d / fn) as z:
                    NPZ[(arm, s, kind)] = {k: z[k] for k in ("test_logits", "test_y", "val_logits", "val_y", "epoch")}
    nanify = lambda xs: np.array([np.nan if x is None else float(x) for x in xs])
    H = {k: {q: nanify(v["history"][q]) for q in ("val_ap", "ema_val_ap", "train_loss", "val_loss", "lr", "seconds", "train_seconds", "eval_seconds")} for k, v in P.items()}
    F = {k: v["final"] for k, v in P.items()}
    val = lambda arm, s, key: {"raw_val": F[(arm, s)]["raw"]["val_ap"], "raw_test": F[(arm, s)]["raw"]["test_ap"],
                               "ema_val": F[(arm, s)]["ema"]["val_ap"], "ema_test": F[(arm, s)]["ema"]["test_ap"]}[key]

    # recorded numbers vs the saved logits and vs the selection rule
    per_task = {}
    for (arm, s, kind), z in NPZ.items():
        pt = macro_ap_tasks(z["test_y"], z["test_logits"]); per_task[(arm, s, kind)] = pt
        A.cmp(f"recorded {kind} test AP = AP from saved logits ({arm} {s})", F[(arm, s)][kind]["test_ap"], np.nanmean(pt), 1e-9)
        A.cmp(f"final_test re-check {kind} val AP = AP from saved val logits ({arm} {s})", F[(arm, s)][kind]["val_ap_recheck"], np.nanmean(macro_ap_tasks(z["val_y"], z["val_logits"])), 1e-9)
        A.cmp(f"re-check within 1e-3 of the val AP recorded in training ({arm} {s} {kind}; GPU non-determinism)", F[(arm, s)][kind]["val_ap_recheck"], F[(arm, s)][kind]["val_ap"], 1e-3)
        A.flag(f"npz epoch = selected {kind} epoch ({arm} {s})", int(z["epoch"]) == F[(arm, s)][kind]["epoch"])
    for (arm, s), h in H.items():
        A.flag(f"raw epoch = first argmax of val AP ({arm} {s})", int(np.argmax(h["val_ap"])) == F[(arm, s)]["raw"]["epoch"])
        A.flag(f"EMA epoch = first argmax of EMA val AP ({arm} {s})", int(np.nanargmax(h["ema_val_ap"])) == F[(arm, s)]["ema"]["epoch"])
    y0 = NPZ[("GPS_ema", 101, "raw")]["test_y"]
    A.flag("same test labels in all 40 files", all(np.array_equal(np.isnan(z["test_y"]), np.isnan(y0)) and np.array_equal(np.nan_to_num(z["test_y"]), np.nan_to_num(y0)) for z in NPZ.values()))
    both = np.array([(y0[:, t] == 1).any() and (y0[:, t] == 0).any() for t in range(y0.shape[1])])
    A.flag("test macro AP covers 127 tasks", int(both.sum()) == 127, f"{int(both.sum())} tasks")

    # ------------------------------------------------------------------ T1
    for r in rd(TF / "tables" / "T1_per_seed_results.csv"):
        k = (r["arm"], int(r["seed"])); f = F[k]
        A.cmp(f"T1 {k}", [fl(r[c]) for c in ("raw_epoch", "raw_val_ap", "raw_test_ap", "ema_epoch", "ema_val_ap", "ema_test_ap")],
              [f["raw"]["epoch_1based"], f["raw"]["val_ap"], f["raw"]["test_ap"], f["ema"]["epoch_1based"], f["ema"]["val_ap"], f["ema"]["test_ap"]])
    # ------------------------------------------------------------------ T2
    for r in rd(TF / "tables" / "T2_mean_sd.csv"):
        arm = r["arm"]; want = [P[(arm, 101)]["params"], 5]
        for key, col in (("raw_val", "raw_val"), ("raw_test", "raw_test"), ("ema_val", "ema_val"), ("ema_test", "ema_test")):
            x = np.array([val(arm, s, key) for s in SEEDS]); want += [x.mean(), x.std(ddof=1)]
        A.cmp(f"T2 {arm}", [fl(r[c]) for c in ("params", "seeds", "raw_val_mean", "raw_val_sd", "raw_test_mean", "raw_test_sd", "ema_val_mean", "ema_val_sd", "ema_test_mean", "ema_test_sd")], want)
    # ------------------------------------------------------------------ T3 and F2
    PS = {}
    for comp in ("GPS_ema", "A_nogate_notrip", "A_gateonly_nobias"):
        for key in METRICS:
            d = [val("PairHGT", s, key) - val(comp, s, key) for s in SEEDS]
            PS[(comp, key)] = (d, paired(d))
    t3 = rd(TF / "tables" / "T3_paired_differences.csv")
    A.flag("T3 has 12 rows (3 comparisons x 4 metrics)", len(t3) == 12)
    for r in t3:
        comp = [c for c in ("GPS_ema", "A_nogate_notrip", "A_gateonly_nobias") if r["comparison"] == f"PairHGT minus {SHORT[c]}"][0]
        key = [k for k, v in METRICS.items() if v == r["metric"]][0]
        d, st = PS[(comp, key)]
        A.cmp(f"T3 {comp} {key}", [fl(r[f"seed{s}"]) for s in SEEDS] + [fl(r[c]) for c in ("mean", "sd", "ci95_lo", "ci95_hi", "t", "p", "seeds_positive", "n")],
              d + [st[c] for c in ("mean", "sd", "lo", "hi", "t", "p", "pos", "n")])
    panel_key = {"a": "raw_val", "b": "raw_test", "c": "ema_test"}
    n2 = 0
    for r in rd(TF / "data" / "F2_paired_differences.csv"):
        comp = [c for c in ("GPS_ema", "A_nogate_notrip", "A_gateonly_nobias") if r["comparison"].endswith(SHORT[c])][0]
        key = panel_key[r["panel"]]; d, st = PS[(comp, key)]
        A.flag(f"F2 metric column matches panel ({r['panel']})", r["metric"] == key)
        if r["series"] == "seed":
            A.cmp(f"F2 seed {comp} {key} {r['seed']}", fl(r["difference"]), d[SEEDS.index(int(r["seed"]))]); n2 += 1
        else:
            A.cmp(f"F2 {r['series']} {comp} {key}", [fl(r[c]) for c in ("difference", "sd", "ci95_lo", "ci95_hi", "t", "p", "seeds_positive")],
                  [st[c] for c in ("mean", "sd", "lo", "hi", "t", "p", "pos")]); n2 += 1
    A.flag("F2 has 45 seed rows + 9 summary rows", n2 == 54, f"{n2} rows")
    # ------------------------------------------------------------------ T4
    nb = json.loads((Path.home() / "thesis" / "pairhgt" / "ConfirmatoryPhase-Arm-PairHGT.ipynb").read_text())
    m_ = re.search(r"ABLATION_RULE_MARGIN\s*=\s*([0-9.]+)", "".join(nb["cells"][1]["source"]))
    margin = float(m_.group(1))
    for r in rd(TF / "tables" / "T4_ablation_rule.csv"):
        comp = "A_nogate_notrip" if "fixed" in r["ablation"] else "A_gateonly_nobias"
        lr_, le_ = PS[(comp, "raw_val")][1]["mean"], PS[(comp, "ema_val")][1]["mean"]
        A.cmp(f"T4 {comp} leads and margin", [fl(r["raw_val_lead"]), fl(r["ema_val_lead"]), fl(r["margin"]), fl(r["raw_test_lead_for_information"]), fl(r["ema_test_lead_for_information"])],
              [lr_, le_, margin, PS[(comp, "raw_test")][1]["mean"], PS[(comp, "ema_test")][1]["mean"]])
        keep = lr_ >= margin and le_ >= margin
        A.flag(f"T4 {comp} rule flags and verdict", (r["raw_rule_met"] == str(lr_ >= margin)) and (r["ema_rule_met"] == str(le_ >= margin)) and (r["verdict"].startswith("rule met") == keep))
    # ------------------------------------------------------------------ T5 and F10 minutes
    t5 = {r["arm"]: r for r in rd(TF / "tables" / "T5_cost.csv")}
    tot_all = 0.0; tim = {}
    for arm in ARMS:
        tr = np.array([np.median(H[(arm, s)]["train_seconds"]) for s in SEEDS]); ev = np.array([np.median(H[(arm, s)]["eval_seconds"]) for s in SEEDS])
        hrs = np.array([np.nansum(H[(arm, s)]["seconds"]) / 3600 for s in SEEDS]); tot_all += hrs.sum(); tim[arm] = (tr, ev)
        r = t5[arm]
        A.cmp(f"T5 {arm}", [fl(r[c]) for c in ("params", "train_s_per_epoch", "train_s_sd", "validation_s_per_epoch", "validation_s_sd", "total_s_per_epoch", "hours_per_seed", "hours_per_seed_sd", "gpu_hours_5_seeds")],
              [P[(arm, 101)]["params"], tr.mean(), tr.std(ddof=1), ev.mean(), ev.std(ddof=1), (tr + ev).mean(), hrs.mean(), hrs.std(ddof=1), hrs.sum()])
    for arm in ARMS:
        A.cmp(f"T5 {arm} time ratio", fl(t5[arm]["ratio_total_time_to_gps"]), (tim[arm][0] + tim[arm][1]).mean() / (tim["GPS_ema"][0] + tim["GPS_ema"][1]).mean())
    A.cmp("T5 all runs GPU hours", fl(t5["all"]["gpu_hours_5_seeds"]), tot_all)
    for r in rd(TF / "data" / "F10_cost.csv"):
        if r["series"] == "literature":
            v = LIT[r["name"]]
            A.cmp(f"F10 literature {r['name']}", [fl(r["test_ap"]), fl(r["sd"]), fl(r["params"])], [v[0], np.nan if v[1] is None else v[1], v[2]], 1e-12)
        elif r["series"] == "this study":
            nm, w = r["name"].rsplit(" (", 1); w = w.rstrip(")")
            arm = [k for k, v in SHORT.items() if v == nm][0]
            x = np.array([val(arm, s, f"{w}_test") for s in SEEDS])
            A.cmp(f"F10 {r['name']}", [fl(r["test_ap"]), fl(r["sd"]), fl(r["params"])], [x.mean(), x.std(ddof=1), P[(arm, 101)]["params"]])
        else:
            arm = [k for k, v in SHORT.items() if v == r["name"]][0]; tr, ev = tim[arm]
            A.cmp(f"F10 minutes per epoch {arm}", [fl(r[c]) for c in ("train_min", "validation_min", "total_min", "total_min_seed_min", "total_min_seed_max")],
                  [tr.mean() / 60, ev.mean() / 60, (tr + ev).mean() / 60, (tr + ev).min() / 60, (tr + ev).max() / 60])
    # ------------------------------------------------------------------ T6 and F8
    n_lab = (~np.isnan(y0)).sum(0); n_pos = np.nansum(y0, 0)
    t6 = rd(TF / "tables" / "T6_per_task_metrics.csv")
    A.flag("T6 has 128 tasks", len(t6) == 128)
    roc = {}
    for arm in ("GPS_ema", "PairHGT"):
        for s in SEEDS:
            z = NPZ[(arm, s, "ema")]
            roc[(arm, s)] = np.array([roc_auc_score(z["test_y"][~np.isnan(z["test_y"][:, t]), t], z["test_logits"][~np.isnan(z["test_y"][:, t]), t]) if both[t] else np.nan for t in range(128)])
    for r in t6:
        t = int(r["task_index"])
        got, want = [fl(r["test_labelled"]), fl(r["test_positives"]), fl(r["test_positive_rate"]), float(r["in_test_macro"] == "True")], [n_lab[t], n_pos[t], n_pos[t] / n_lab[t], float(both[t])]
        for arm in ARMS:
            for kind in ("raw", "ema"):
                x = np.array([per_task[(arm, s, kind)][t] for s in SEEDS])
                got += [fl(r[f"{arm}_{kind}_test_ap_mean"]), fl(r[f"{arm}_{kind}_test_ap_sd"])]
                want += [x.mean() if both[t] else np.nan, x.std(ddof=1) if both[t] else np.nan]
        g = np.array([per_task[("PairHGT", s, "ema")][t] - per_task[("GPS_ema", s, "ema")][t] for s in SEEDS])
        got += [fl(r["GPS_ema_ema_test_rocauc_mean"]), fl(r["PairHGT_ema_test_rocauc_mean"]), fl(r["gain_ema_mean"]), fl(r["gain_ema_min"]), fl(r["gain_ema_max"]), fl(r["gain_ema_seeds_positive"])]
        want += [np.mean([roc[("GPS_ema", s)][t] for s in SEEDS]), np.mean([roc[("PairHGT", s)][t] for s in SEEDS])] + ([g.mean(), g.min(), g.max(), (g > 0).sum()] if both[t] else [np.nan] * 3 + [np.nan])
        A.cmp(f"T6 task {t}", got, want, 1e-9)
    f8 = rd(TF / "data" / "F8_per_task_gain.csv")
    gains = {}
    for t in np.where(both)[0]:
        g = np.array([per_task[("PairHGT", s, "ema")][t] - per_task[("GPS_ema", s, "ema")][t] for s in SEEDS]); gains[t] = g
    A.flag("F8 has 127 tasks, sorted by mean gain", len(f8) == 127 and [fl(r["mean_difference"]) for r in f8] == sorted(fl(r["mean_difference"]) for r in f8))
    f8s = rd(TF / "data" / "F8_per_task_gain_summary.csv")[0]
    mg_ = np.array([gains[t].mean() for t in sorted(gains)]); pr_ = np.array([n_pos[t] / n_lab[t] for t in sorted(gains)])
    rho_, p_ = stats.spearmanr(mg_, pr_)
    A.cmp("F8 summary file", [fl(f8s[c]) for c in ("tasks", "mean_difference_over_tasks", "macro_difference_ema_test", "tasks_above_0", "tasks_below_0", "spearman_rho_gain_vs_positive_rate", "spearman_p")],
          [127, mg_.mean(), PS[("GPS_ema", "ema_test")][1]["mean"], (mg_ > 0).sum(), (mg_ < 0).sum(), rho_, p_], 1e-9)
    for r in f8:
        t = int(r["task_index"]); g = gains[t]
        A.cmp(f"F8 task {t}", [fl(r[c]) for c in ("positive_rate", "mean_difference", "min_seed", "max_seed", "seeds_positive")] + [fl(r[f"seed{s}"]) for s in SEEDS],
              [n_pos[t] / n_lab[t], g.mean(), g.min(), g.max(), (g > 0).sum()] + list(g))
    A.cmp("F8 mean of per-task gains = macro EMA test difference", np.mean([gains[t].mean() for t in gains]), PS[("GPS_ema", "ema_test")][1]["mean"], 1e-12)
    # ------------------------------------------------------------------ F1, F12 (curves and selected epochs)
    for r in rd(TF / "data" / "F1_validation_curves.csv"):
        arm = r["arm"]; key = "val_ap" if r["weights"] == "raw" else "ema_val_ap"
        if r["series"] == "selected":
            s = int(r["seed"]); kind = r["weights"]
            A.cmp(f"F1 selected {arm} {s} {kind}", [fl(r["epoch"]), fl(r["ap"])], [F[(arm, s)][kind]["epoch_1based"], F[(arm, s)][kind]["val_ap"]])
        else:
            e = int(r["epoch"]) - 1; x = np.array([H[(arm, s)][key][e] for s in SEEDS])
            A.cmp(f"F1 curve {arm} {r['weights']}", [fl(r["mean"]), fl(r["min"]), fl(r["max"])] + [fl(r[f"seed{s}"]) for s in SEEDS], [x.mean(), x.min(), x.max()] + list(x))
    for tag, key, kind in (("F12a", "val_ap", "raw"), ("F12b", "ema_val_ap", "ema")):
        rows = rd(TF / "data" / f"{tag}_validation_curves_per_seed_{kind}.csv")
        got = np.array([fl(r["ap"]) for r in rows]); want = np.array([H[(r["arm"], int(r["seed"]))][key][int(r["epoch"]) - 1] for r in rows])
        A.cmp(f"{tag} curves ({len(rows)} values)", got, want)
        sel_ok = all((r["selected"] == "True") == (int(r["epoch"]) == F[(r["arm"], int(r["seed"]))][kind]["epoch_1based"]) for r in rows)
        A.flag(f"{tag} selected flags", sel_ok and len(rows) == 2000)
    # ------------------------------------------------------------------ F3
    for r in rd(TF / "data" / "F3_ablation_test_ap.csv"):
        key = f"{r['weights']}_test"
        if r["series"] == "seed":
            A.cmp(f"F3 seed {r['arm']} {r['seed']} {key}", fl(r["test_ap"]), val(r["arm"], int(r["seed"]), key))
        else:
            x = np.array([val(r["arm"], s, key) for s in SEEDS]); se = x.std(ddof=1) / math.sqrt(5); tq = stats.t.ppf(0.975, 4)
            A.cmp(f"F3 mean {r['arm']} {key}", [fl(r[c]) for c in ("test_ap", "ci95_lo", "ci95_hi", "sd")], [x.mean(), x.mean() - tq * se, x.mean() + tq * se, x.std(ddof=1)])
    # ------------------------------------------------------------------ F4
    for r in rd(TF / "data" / "F4_training_dynamics.csv"):
        q = r["quantity"]; e = int(r["epoch"]) - 1
        if r["series"] == "curve":
            x = np.array([H[(r["arm"], s)][q][e] for s in SEEDS])
            A.cmp(f"F4 {q} {r['arm']}", [fl(r["mean"]), fl(r["min"]), fl(r["max"])] + [fl(r[f"seed{s}"]) for s in SEEDS], [x.mean(), x.min(), x.max()] + list(x))
        else:
            allv = np.array([H[(arm, s)]["lr"][e] for arm in ARMS for s in SEEDS])
            A.cmp(f"F4 lr epoch {e + 1} (identical in all 20 runs)", [fl(r["value"]), allv.max() - allv.min()], [allv[0], 0.0], 1e-15)
    # ------------------------------------------------------------------ F5
    for r in rd(TF / "data" / "F5_ema_effect.csv"):
        if r["panel"] == "a":
            e = int(r["epoch"]) - 1; x = np.array([H[(r["arm"], s)]["ema_val_ap"][e] - H[(r["arm"], s)]["val_ap"][e] for s in SEEDS])
            A.cmp(f"F5a {r['arm']}", [fl(r["ema_minus_raw_val_ap"])] + [fl(r[f"seed{s}"]) for s in SEEDS], [np.mean(x)] + list(x))
        else:
            x = np.array([val(r["arm"], s, "ema_test") - val(r["arm"], s, "raw_test") for s in SEEDS])
            if r["series"] == "seed":
                A.cmp(f"F5b seed {r['arm']} {r['seed']}", fl(r["ema_minus_raw_test_ap"]), x[SEEDS.index(int(r["seed"]))])
            else:
                A.cmp(f"F5b mean {r['arm']}", [fl(r["ema_minus_raw_test_ap"]), fl(r["sd"])], [x.mean(), x.std(ddof=1)])
    # ------------------------------------------------------------------ F11
    f11 = rd(TF / "data" / "F11_power.csv")
    A.flag("F11 data file holds only numeric rows (3 metrics x seeds 3 to 20)", len(f11) == 54 and all(r["seeds"].isdigit() for r in f11), f"{len(f11)} rows")
    for r in rd(TF / "data" / "F11_power_summary.csv"):
        key = r["metric"]; st = PS[("GPS_ema", key)][1]
        need = next((n for n in range(3, 21) if detectable(st["sd"], n) <= abs(st["mean"])), np.nan)
        A.cmp(f"F11 summary {key}", [fl(r[c]) for c in ("sd_paired", "observed_mean_difference", "detectable_difference_at_5_seeds", "smallest_seeds_detecting_observed")],
              [st["sd"], st["mean"], detectable(st["sd"], 5), need], 1e-7)
    for r in f11:
        key = r["metric"]; d, st = PS[("GPS_ema", key)]
        A.cmp(f"F11 {key} n={r['seeds']}", [fl(r["sd_paired"]), fl(r["observed_mean_difference"]), fl(r["detectable_difference"])], [st["sd"], st["mean"], detectable(st["sd"], int(r["seeds"]))], 1e-7)
    # ------------------------------------------------------------------ F9 (from the raw sums of the hooks)
    z = np.load(TF / "data" / "F9_pair_channel_raw.npz")
    for r in rd(TF / "data" / "F9_pair_channel.csv"):
        q, L, D = r["quantity"], int(r["layer"]) - 1, (8 if r["distance"] == ">7" else int(r["distance"]))     # bucket 8 = more than 7 hops or not connected
        per = []
        for s in SEEDS:
            sm, ct = z[f"s{s}_{q}_sum"][L, D], z[f"s{s}_{q}_count"][L, D]
            per.append(sm.sum() / (ct * sm.size) if r["head"].startswith("mean") else sm[int(r["head"]) - 1] / ct)
        per = np.array(per)
        A.cmp(f"F9 {q} layer {L + 1} distance {D} head {r['head']}", [fl(r["mean"]), fl(r["seed_sd"]), fl(r["seed_min"]), fl(r["seed_max"])] + [fl(r[f"seed{s}"]) for s in SEEDS],
              [per.mean(), per.std(ddof=1), per.min(), per.max()] + list(per), 1e-9)
    # ------------------------------------------------------------------ F7 (calibration numbers, EMA weights)
    f7 = rd(TF / "data" / "F7_calibration.csv")
    srow = {r["arm"]: r for r in f7 if r.get("ece_equal_width_mean")}
    for arm in ("GPS_ema", "PairHGT"):
        ew, ec, br = [], [], []
        for s in SEEDS:
            zz = NPZ[(arm, s, "ema")]; lab = ~np.isnan(zz["test_y"])
            y = zz["test_y"][lab]; p = 0.5 * (1 + np.tanh(0.5 * zz["test_logits"][lab].astype(np.float64)))
            idx = np.clip(np.floor(p * 15).astype(int), 0, 14)
            ew.append(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(15) if (idx == b).any()) / p.size)
            order = np.argsort(p, kind="stable"); chunks = np.array_split(order, 15)
            ec.append(sum(abs(p[c].mean() - y[c].mean()) * c.size for c in chunks) / p.size)
            br.append(np.mean((p - y) ** 2))
        r = srow.get(arm)
        if r is None:
            A.flag(f"F7 summary row for {arm}", False, "not found"); continue
        A.cmp(f"F7 {arm} Brier per seed", [fl(r[f"brier_seed{s}"]) for s in SEEDS], br, 1e-9)
        A.cmp(f"F7 {arm} ECE equal width per seed", [fl(r[f"ece_w_seed{s}"]) for s in SEEDS], ew, 1e-6)
        A.cmp(f"F7 {arm} ECE equal count per seed (implementation may differ in tie handling)", [fl(r[f"ece_c_seed{s}"]) for s in SEEDS], ec, 2e-4)
    # ------------------------------------------------------------------ captions and table text: writing rules and the quoted numbers
    texts = {p.name: p.read_text() for p in [TF / "captions.md", TF / "README.md"] + sorted((TF / "tables").glob("*.tex")) + [TF / "environment" / "setup_table.tex"]}
    for name, txt in texts.items():
        low = txt.lower()
        bad = [w for w in BANNED if re.search(rf"\b{w}\b", low)]
        A.flag(f"{name}: no banned words", not bad, f"found {bad}")
        A.flag(f"{name}: no em or en dashes", "—" not in txt and "–" not in txt)
        sig = [m.start() for m in re.finditer(r"\bsignifican", low)]
        A.flag(f"{name}: 'significant' only next to a stated test", all(re.search(r"test|t-test|p\s*[<=]", low[max(0, i - 200): i + 200]) for i in sig), f"{len(sig)} uses")
    cap = texts["captions.md"]
    st = PS[("GPS_ema", "ema_test")][1]
    for label, v in (("EMA test mean", st["mean"]), ("EMA test lo", st["lo"]), ("EMA test hi", st["hi"])):
        s4 = f"{v:.4f}".lstrip("0") if v > 0 else f"{v:.4f}"
        A.flag(f"captions quote {label} {v:+.4f}", (f"{v:.4f}" in cap) or (s4 in cap), "number not found in captions.md")
    # ------------------------------------------------------------------ every number quoted in the captions, recomputed here
    def quote(item, s):
        return A.flag(f"captions: {item} ({s})", s in cap, "not found in captions.md")
    mg = {t: gains[t].mean() for t in gains}
    up, down = sum(v > 0 for v in mg.values()), sum(v < 0 for v in mg.values())
    quote("F8 tasks above and below 0", f"{up} tasks lie above 0 and {down} below")
    tt = sorted(mg); rho, pv = stats.spearmanr([mg[t] for t in tt], [n_pos[t] / n_lab[t] for t in tt])
    quote("F8 Spearman correlation", f"Spearman rank correlation {rho:.2f} (p = {pv:.2f}")
    # F0 caption: every number from prereg.json of the PairHGT arm, the parameter counts from progress.json, the gate start from the notebook
    pre = {arm: json.loads((base / "outputs" / f"gps_conf_{arm}_ep100_molpcba" / "prereg.json").read_text())["frozen"]["config"] for arm in ARMS}
    cf = pre["PairHGT"]
    d_, pe_, dp_, sm_ = cf["dim_hidden"], cf["rwse_dim"], cf["pair_dim"], cf["spd_max"]
    for item, s_ in (("F0 atom width", f"OGB AtomEncoder ({d_ - pe_} dimensions)"), ("F0 RWSE width", f"linear encoding ({pe_} dimensions)"),
                     ("F0 RWSE steps", f"random walks of 1 to {cf['rwse_steps']} steps"), ("F0 bond width", f"OGB BondEncoder ({d_})"),
                     ("F0 pair width", f"embedding ({dp_} dimensions)"), ("F0 distance buckets", f"(0 to {sm_} bonds, or more than {sm_} or not connected: {sm_ + 2} buckets)"),
                     ("F0 pair bond width", f"plus a {dp_}-dimensional bond embedding"), ("F0 layers", f"After {cf['layers']} layers"),
                     ("F0 tasks", f"the {cf['num_tasks']} task logits"), ("F0 heads", f"({cf['n_heads']} heads of width d_h = {d_ // cf['n_heads']})"),
                     ("F0 pair dropout", f"residual with dropout {cf['pair_dropout']:g}"),
                     ("F0 dropout", f"Dropout {cf['dropout']:g} on the node path and {cf['attn_dropout']:g} on the attention weights"),
                     ("F0 gate start", f"starts at sigmoid(2) = {1 / (1 + math.exp(-2)):.2f}")):
        quote(item, s_)
    nbp = base.parent.parent / "pairhgt" / "ConfirmatoryPhase-Arm-PairHGT.ipynb"
    nbsrc = nbp.read_text() if nbp.exists() else ""
    A.flag("F0 gate start: the notebook initialises the gate bias at 2.0 and its weights at 0", "nn.init.zeros_(self.gate_proj.weight); nn.init.constant_(self.gate_proj.bias, 2.0)" in nbsrc,
           f"notebook {'found' if nbsrc else 'not found'}")
    npar = {arm: {P[(arm, s)]["params"] for s in SEEDS} for arm in ARMS}
    A.flag("F0 parameter counts: one count per arm, the two ablations equal", all(len(v) == 1 for v in npar.values()) and npar["A_nogate_notrip"] == npar["A_gateonly_nobias"])
    pc = {a_: next(iter(v)) for a_, v in npar.items()}
    quote("F0 parameter counts", f"{pc['GPS_ema']:,} (GPS + EMA), {pc['PairHGT']:,} (PairHGT) and {pc['A_nogate_notrip']:,} (each ablation)")
    A.flag("F0 ablation markers: Gate only has no pair bias, Gate fixed at 1 has no value gate",
           (pre["A_gateonly_nobias"]["pair_bias"], pre["A_gateonly_nobias"]["value_gate"], pre["A_nogate_notrip"]["pair_bias"], pre["A_nogate_notrip"]["value_gate"]) == (False, True, True, False)
           and "the arm Gate only (green diamond) has no pair bias; the arm Gate fixed at 1 (orange triangle) has no value gate" in cap)
    f0j = TF / "data" / "F0_architecture_check.json"
    A.flag("F0 drawing checked against code, configuration and parameter counts (make_architecture.py)", f0j.exists() and json.loads(f0j.read_text())["all_pass"])
    sd_max = {}
    for q in ("gate", "bias"):
        per = np.array([[z[f"s{s}_{q}_sum"][L_].sum(-1) / (z[f"s{s}_{q}_count"][L_] * z[f"s{s}_{q}_sum"].shape[-1]) for L_ in range(z[f"s{s}_{q}_sum"].shape[0])] for s in SEEDS])
        sd_max[q] = np.nanmax(per.std(axis=0, ddof=1))
    quote("F9 largest seed SD", f"up to {sd_max['gate']:.2f} for the gate and {sd_max['bias']:.2f} for the bias")
    for key, nm in (("raw_val", "raw validation"), ("raw_test", "raw test"), ("ema_test", "EMA test")):
        quote(f"F11 detectable difference with 5 seeds, {key}", f"{detectable(PS[('GPS_ema', key)][1]['sd'], 5):.4f} ({nm})")
    cal = {}
    for arm in ("GPS_ema", "PairHGT"):
        ew, ec, br = [], [], []
        for s in SEEDS:
            zz = NPZ[(arm, s, "ema")]; lab = ~np.isnan(zz["test_y"]); y = zz["test_y"][lab]
            p = 0.5 * (1 + np.tanh(0.5 * zz["test_logits"][lab].astype(np.float64)))
            idx = np.clip(np.floor(p * 15).astype(int), 0, 14)
            ew.append(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(15) if (idx == b).any()) / p.size)
            br.append(np.mean((p - y) ** 2))
        cal[arm] = (np.mean(ew), np.std(ew, ddof=1), np.mean(br), np.std(br, ddof=1))
    hist = {}
    for arm in ("GPS_ema", "PairHGT"):
        pp, yy = [], []
        for s in SEEDS:
            zz = NPZ[(arm, s, "ema")]; lab = ~np.isnan(zz["test_y"])
            pp.append(0.5 * (1 + np.tanh(0.5 * zz["test_logits"][lab].astype(np.float64)))); yy.append(zz["test_y"][lab])
        pp, yy = np.concatenate(pp), np.concatenate(yy)
        for cls, yv in (("negative", 0), ("positive", 1)):
            h, _ = np.histogram(pp[yy == yv], bins=np.linspace(0, 1, 51))
            hist[(arm, cls)] = h / (yy == yv).sum()
    f7h = [r for r in f7 if r["panel"] in ("b", "c")]
    for arm in ("GPS_ema", "PairHGT"):
        for cls in ("negative", "positive"):
            got = np.array([fl(r["fraction_of_class"]) for r in f7h if r["arm"] == arm and r["true_class"] == cls])
            A.cmp(f"F7 histogram {arm} {cls} (50 equal-width bins)", got, hist[(arm, cls)], 1e-9)
    rel = 0.0
    for cls in ("negative", "positive"):
        a_, b_ = hist[("GPS_ema", cls)], hist[("PairHGT", cls)]; ok_ = (a_ > 0) & (b_ > 0)
        rel = max(rel, np.max(np.abs(b_[ok_] / a_[ok_] - 1)), np.max(np.abs(a_[ok_] / b_[ok_] - 1)))
    quote("F7 histograms of the two arms", f"differ by at most {math.ceil(rel * 100)}% in any bin")
    quote("F7 ECE equal width",f"15 equal-width bins {cal['GPS_ema'][0]:.4f} (SD {cal['GPS_ema'][1]:.4f}) for GPS + EMA and {cal['PairHGT'][0]:.4f} (SD {cal['PairHGT'][1]:.4f}) for PairHGT")
    quote("F7 Brier", f"Brier score {cal['GPS_ema'][2]:.5f} (SD {cal['GPS_ema'][3]:.5f}) and {cal['PairHGT'][2]:.5f} (SD {cal['PairHGT'][3]:.5f})")
    for arm, nm in (("GPS_ema", "GPS + EMA"), ("A_gateonly_nobias", "gate only"), ("A_nogate_notrip", "gate fixed at 1"), ("PairHGT", "PairHGT")):
        x = np.mean([val(arm, s, "ema_test") - val(arm, s, "raw_test") for s in SEEDS])
        quote(f"F5 mean EMA gain {arm}", f"{nm} {x:+.4f}")
    quote("F6 fraction of positives", f"({n_pos.sum() / n_lab.sum():.4f})")
    lr0 = H[("GPS_ema", 101)]["lr"]
    quote("F4 learning rate", f"linear warm-up from {lr0[0]:.0e} in epoch 1 to {lr0.max():.4f} in epoch {int(np.argmax(lr0)) + 1}, then cosine decay to {lr0[-1]:.1e} in epoch 100")
    tlm = np.mean([H[("GPS_ema", s)]["train_loss"][:2] for s in SEEDS], axis=0)
    quote("F4 training loss of epochs 1 and 2", f"(mean {tlm[0]:.3f} and {tlm[1]:.3f} for GPS + EMA)")
    low = [(arm, s, e + 1) for (arm, s), h in H.items() for e in range(10, 100) if h["ema_val_ap"][e] < 0.16 or h["val_ap"][e] < 0.16]
    A.flag("F12: after epoch 10, only gate fixed at 1 seed 101 (EMA, epochs 18 to 20) lies below the 0.16 axis start",
           sorted(set((a_, s_) for a_, s_, _ in low)) == [("A_nogate_notrip", 101)] and [e for *_, e in low] == [18, 19, 20], f"{low}")
    quote("F12 lowest value", f"(lowest {np.nanmin(H[('A_nogate_notrip', 101)]['ema_val_ap'][17:20]):.4f})")
    c5 = json.loads((TF / "data" / "check5_ema_reproduction.json").read_text())
    quote("F9 reproduction of the validation AP", f"within {max(r['abs_diff'] for r in c5['results']):.7f}".rstrip("0"))
    # the training-instability note (gradient norms of progress.json, epochs after the 5 warm-up epochs)
    late = {k: np.where(nanify(P[k]["history"]["grad_norm_max"])[5:] > 5)[0] + 5 for k in P}
    unst = [k for k, v in late.items() if len(v) >= 10]
    A.flag("exactly one run is unstable after warm-up (gate fixed at 1, seed 101)", unst == [("A_nogate_notrip", 101)], f"{unst}")
    if unst == [("A_nogate_notrip", 101)]:
        k = unst[0]; gx = nanify(P[k]["history"]["grad_norm_max"]); on = int(late[k][0])
        quote("instability onset, count and maximum", f"From epoch {on + 1} on, the largest gradient norm of an epoch (before clipping at 1.0) exceeded 5 in {len(late[k])} of the remaining {100 - on} epochs, with a maximum of {np.nanmax(gx):.0f}")
        ev = nanify(P[k]["history"]["ema_val_ap"]); pk = int(np.nanargmax(ev[5:on])) + 5; lo = int(np.nanargmin(ev[pk:on + 10])) + pk
        quote("gradient norm before the onset", f"between the warm-up and epoch {on} it was at most {np.nanmax(gx[5:on]):.1f}")
        quote("EMA validation AP drop", f"Its EMA validation AP fell from {ev[pk]:.3f} (epoch {pk + 1}) to {ev[lo]:.3f} (epoch {lo + 1})")
        quote("other runs", f"No other run has more than {max(len(v) for kk, v in late.items() if kk != k)} epochs with a gradient norm above 5 after the warm-up")
        rest = [s for s in SEEDS if s != 101]
        lr_ = np.mean([val("PairHGT", s, "raw_val") - val("A_nogate_notrip", s, "raw_val") for s in rest])
        le_ = np.mean([val("PairHGT", s, "ema_val") - val("A_nogate_notrip", s, "ema_val") for s in rest])
        quote("leads without that seed", f"would be {lr_:+.4f} (raw) and {le_:+.4f} (EMA)")
        A.flag("no non-finite step in that run", np.nansum(nanify(P[k]["history"]["nonfinite_skipped"])) == 0)
    # T5 inference columns against the measurement file
    inf_p = TF / "data" / "inference_time.json"
    if inf_p.exists():
        inf = json.loads(inf_p.read_text())
        for arm in ARMS:
            v = inf["arms"][arm]
            A.cmp(f"T5 {arm} inference columns = inference_time.json", [fl(t5[arm][c]) for c in ("inference_forward_s_per_validation_pass", "inference_forward_ms_per_molecule", "inference_latency_bs1_ms_median")],
                  [v["forward_s_per_pass"], v["forward_ms_per_molecule"], v["latency_bs1_ms_median"]], 1e-12)
            A.flag(f"inference model of {arm} reproduces its recorded validation AP", v["val_ap_abs_diff"] < 1e-3, f"{v['val_ap_abs_diff']:.2e}")
    # ------------------------------------------------------------------ numbers printed inside the figures (text extracted from the PDFs)
    import subprocess

    def pdf_text(name):
        out = subprocess.run(["pdftotext", "-raw", str(TF / "report" / f"{name}.pdf"), "-"], capture_output=True, text=True).stdout
        return out.replace("−", "-")

    def in_fig(name, item, strings):
        txt = re.sub(r"\s+", "", pdf_text(name))                 # pdftotext drops some spaces between text runs: compare without whitespace
        miss = [x for x in strings if re.sub(r"\s+", "", x) not in txt]
        return A.flag(f"figure text {name}: {item}", not miss, f"missing {miss[:8]}")
    roc_micro, ap_micro, roc_macro = {}, {}, {}
    for arm in ("GPS_ema", "PairHGT"):
        r1, a1 = [], []
        for s in SEEDS:
            zz = NPZ[(arm, s, "ema")]; lab = ~np.isnan(zz["test_y"])
            r1.append(roc_auc_score(zz["test_y"][lab], zz["test_logits"][lab])); a1.append(average_precision_score(zz["test_y"][lab], zz["test_logits"][lab]))
        roc_micro[arm], ap_micro[arm] = np.mean(r1), np.mean(a1)
        roc_macro[arm] = np.mean([np.nanmean(roc[(arm, s)]) for s in SEEDS])
    for arm, nm in (("GPS_ema", "GPS + EMA"), ("PairHGT", "PairHGT")):
        mac_ap = np.mean([val(arm, s, "ema_test") for s in SEEDS])
        in_fig("F6_roc_pr", f"legend values of {arm} (micro and macro ROC-AUC and AP, EMA weights, mean over seeds)",
               [f"{nm}, AUC {roc_micro[arm]:.4f}", f"{nm}, AP {ap_micro[arm]:.4f}", f"{nm}, AUC {roc_macro[arm]:.4f}", f"{nm}, AP {mac_ap:.4f}"])
    in_fig("F6_roc_pr", "positive rate lines", [f"positive rate {n_pos.sum() / n_lab.sum():.4f}", f"mean task positive rate {np.mean(n_pos[both] / n_lab[both]):.4f}"])
    in_fig("F8_per_task_gain", "task counts", [f"{up} tasks above 0", f"{down} tasks below 0"])
    in_fig("F10_cost", "minutes per epoch labels", [f"{(tim[a][0] + tim[a][1]).mean() / 60:.2f}" for a in ARMS])
    in_fig("F11_power", "observed differences and SDs", [f"observed, EMA test {PS[('GPS_ema', 'ema_test')][1]['mean']:+.4f}", f"observed, raw test {PS[('GPS_ema', 'raw_test')][1]['mean']:+.4f}",
                                                          f"observed {PS[('GPS_ema', 'raw_val')][1]['mean']:+.4f}"] +
           [f"(SD {PS[('GPS_ema', k)][1]['sd']:.4f})" for k in ("raw_val", "raw_test", "ema_test")])
    toks = pdf_text("F9_pair_channel").split()
    for q, dec in (("gate", 2), ("bias", 1)):
        per = np.array([[z[f"s{s}_{q}_sum"][L_].sum(-1) / (z[f"s{s}_{q}_count"][L_] * z[f"s{s}_{q}_sum"].shape[-1]) for L_ in range(5)] for s in SEEDS]).mean(0)
        want = [f"{v:.{dec}f}".replace("-0.0", "0.0") if abs(v) < 0.05 and dec == 1 else f"{v:.{dec}f}" for v in per.ravel()]
        pool = list(toks); miss = []
        for w in want:
            if w in pool:
                pool.remove(w)
            else:
                miss.append(w)
        A.flag(f"figure text F9_pair_channel: all 45 {q} cell values ({dec} decimals) printed as recomputed", not miss, f"missing {miss[:8]}")
    # ------------------------------------------------------------------ LaTeX tables against their CSVs (rounded to 4 decimals)
    for tex, csvf, cols in (("T2_mean_sd.tex", "T2_mean_sd.csv", ("raw_test_mean", "raw_test_sd", "ema_test_mean", "ema_test_sd", "raw_val_mean", "ema_val_mean")),
                            ("T1_per_seed_results.tex", "T1_per_seed_results.csv", ("raw_val_ap", "raw_test_ap", "ema_val_ap", "ema_test_ap")),
                            ("T3_paired_differences.tex", "T3_paired_differences.csv", ("mean", "sd", "ci95_lo", "ci95_hi"))):
        body = (TF / "tables" / tex).read_text()
        missing = []
        for r in rd(TF / "tables" / csvf):
            for c in cols:
                v = fl(r[c])
                cands = {f"{v:.4f}", f"{v:+.4f}", f"{v:.4f}".replace("-", "$-$"), f"{v:+.4f}".replace("-", "$-$"), f"{v:.4f}".replace("-", "-"), f"{abs(v):.4f}"}
                if not any(cnd in body for cnd in cands):
                    missing.append(f"{c}={v:.4f}")
        A.flag(f"{tex}: every number of {csvf} appears rounded to 4 decimals", not missing, f"missing {missing[:6]}")

    # ------------------------------------------------------------------ report
    n_ok = sum(r["ok"] for r in A.rows); n_val = sum(r["n"] for r in A.rows)
    out = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1), comparisons=len(A.rows), passed=n_ok, values_compared=n_val, rows=A.rows)
    (TF / "data" / "audit.json").write_text(json.dumps(out, indent=1, default=float))
    fails = [r for r in A.rows if not r["ok"]]
    lines = ["# Independent audit of the figures and tables", "",
             f"Written {out['written']} by `scripts/audit.py`, which shares no code with `runs.py`, `make_figures.py` or `verify.py`: every number is recomputed "
             "from `progress.json` and the saved logits with numpy, scipy and scikit-learn and compared with the files in `tables/` and `data/`.", "",
             f"**Result: {n_ok} of {len(A.rows)} comparisons passed ({n_val:,} values compared).**", ""]
    if fails:
        lines += ["## Differences", "", "| Item | Values | Largest difference | Tolerance | Note |", "|---|---|---|---|---|"] + \
                 [f"| {r['item']} | {r['n']} | {r['max_abs_diff']:.3g} | {r['tol']:g} | {r.get('note', '')} |" for r in fails] + [""]
    groups = {}
    for r in A.rows:
        g = r["item"].split(" ")[0]
        groups.setdefault(g, [0, 0, 0, 0.0]); groups[g][0] += 1; groups[g][1] += r["ok"]; groups[g][2] += r["n"]
        groups[g][3] = max(groups[g][3], r["max_abs_diff"] if r["max_abs_diff"] == r["max_abs_diff"] else 0)
    lines += ["## By file or quantity", "", "| Group | Comparisons | Passed | Values | Largest difference |", "|---|---|---|---|---|"] + \
             [f"| {g} | {v[0]} | {v[1]} | {v[2]:,} | {v[3]:.2g} |" for g, v in groups.items()]
    (TF / "audit.md").write_text("\n".join(lines) + "\n")
    print(f"audit: {n_ok}/{len(A.rows)} comparisons passed, {n_val:,} values, {out['seconds']} s")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
