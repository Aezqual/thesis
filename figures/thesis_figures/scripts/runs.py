"""Shared, read-only access to the PairHGT confirmatory runs, the official AP rule and the paired statistics.

Nothing here writes into the run folders. All text written by the scripts goes through `sanitize` (user name, host
name and home path replaced by <user>, <host>, <home>).
"""
from __future__ import annotations

import getpass
import hashlib
import json
import math
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = ("GPS_ema", "PairHGT", "A_nogate_notrip", "A_gateonly_nobias")
F3_ORDER = ("GPS_ema", "A_gateonly_nobias", "A_nogate_notrip", "PairHGT")
NAME = {"GPS_ema": "GPS + EMA", "PairHGT": "PairHGT", "A_nogate_notrip": "PairHGT, gate fixed at 1",
        "A_gateonly_nobias": "PairHGT, gate only"}
SHORT = {"GPS_ema": "GPS + EMA", "PairHGT": "PairHGT", "A_nogate_notrip": "Gate fixed at 1", "A_gateonly_nobias": "Gate only"}
FLAGS = {"GPS_ema": ("no", "no"), "PairHGT": ("yes", "yes"), "A_nogate_notrip": ("yes", "no"), "A_gateonly_nobias": ("no", "yes")}
PARAMS = {"GPS_ema": 9_744_860, "PairHGT": 9_751_972, "A_nogate_notrip": 9_751_632, "A_gateonly_nobias": 9_751_632}
SEEDS = (101, 202, 323, 432, 543)
EXPLORATORY_SEEDS = (28, 11, 87, 32, 43, 13)

# Section 2 of the task: the run table (rounded to 4 decimals), used only as a cross-check.
EXPECTED = {
    "GPS_ema": dict(raw_val=[0.3044, 0.3020, 0.2984, 0.3028, 0.3040], raw_test=[0.2900, 0.2897, 0.2948, 0.2916, 0.2861],
                    ema_test=[0.2995, 0.2947, 0.2994, 0.2998, 0.2964], raw_epoch=[56, 51, 53, 51, 51]),
    "PairHGT": dict(raw_val=[0.3056, 0.3036, 0.3005, 0.3045, 0.3028], raw_test=[0.2943, 0.2963, 0.2967, 0.2982, 0.2962],
                    ema_test=[0.3043, 0.3062, 0.3050, 0.3119, 0.3033], raw_epoch=[39, 62, 50, 48, 39]),
    "A_nogate_notrip": dict(raw_val=[0.2973, 0.3003, 0.3064, 0.3036, 0.3020], raw_test=[0.2909, 0.2936, 0.2938, 0.2968, 0.2907],
                            ema_test=[0.2916, 0.3026, 0.3043, 0.3072, 0.2963], raw_epoch=[91, 49, 39, 55, 56]),
    "A_gateonly_nobias": dict(raw_val=[0.2979, 0.3018, 0.2991, 0.3032, 0.3011], raw_test=[0.2927, 0.2914, 0.2917, 0.2943, 0.2921],
                              ema_test=[0.3014, 0.3002, 0.2999, 0.3030, 0.2992], raw_epoch=[42, 46, 37, 50, 36]),
}
EXPECTED_PAIRED = {"raw_val": (0.0011, -0.0006, 0.0027), "raw_test": (0.0059, 0.0021, 0.0097), "ema_test": (0.0082, 0.0040, 0.0124)}

# Literature points for F10 (test AP, 10 seeds, no external data), as given in the task (not re-checked here).
LITERATURE = [("GraphGPS", 0.2907, 0.0028, 9.7e6), ("PDF", 0.3031, None, 3.8e6), ("PAS", 0.3012, None, 5.6e6),
              ("GINE+bot", 0.2994, None, 5.5e6), ("CRaWl", 0.2986, None, 6.1e6), ("GatedGCN+", 0.2981, None, 6.0e6)]


# ----------------------------------------------------------------------------------------- base folder, privacy
def find_base(arg: str | None) -> Path:
    """The folder that holds checkpoints/gps_conf_*_ep100_molpcba. Given, or searched in the usual places."""
    here = Path(__file__).resolve()
    cands = [Path(arg).expanduser()] if arg else [Path.home() / "ADIBA-CAPSTONE", Path(r"D:\ADIBA-CAPSTONE"),
                                                  Path.home() / "thesis" / "outputs" / "pairhgt", Path.cwd(), here.parents[2]]
    for c in cands:
        if c.exists() and any((c / "checkpoints").glob("gps_conf_*_ep100_molpcba")):
            return c.resolve()
    raise SystemExit(f"No base folder with checkpoints/gps_conf_*_ep100_molpcba found (tried {[str(c) for c in cands]}). Pass --base.")


_HOME, _USER, _HOST = str(Path.home()), getpass.getuser(), socket.gethostname()


def sanitize(text: str) -> str:
    text = text.replace(_HOME, "<home>")
    if _HOST:
        text = re.sub(rf"(?<![\w-]){re.escape(_HOST)}(?![\w-])", "<host>", text)
    if _USER:
        text = re.sub(rf"(?<![\w-]){re.escape(_USER)}(?![\w-])", "<user>", text)
    return text


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sanitize(text), encoding="utf-8")
    return path


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------- runs
def nanify(xs) -> np.ndarray:
    return np.array([np.nan if x is None else float(x) for x in (xs or [])], dtype=float)


@dataclass
class Run:
    arm: str
    seed: int
    dir: Path
    prog: dict
    _preds: dict = field(default_factory=dict, repr=False)

    @property
    def hist(self) -> dict:
        return self.prog["history"]

    def curve(self, key: str) -> np.ndarray:
        return nanify(self.hist[key])

    def final(self, kind: str) -> dict:
        return self.prog["final"][kind]

    def preds(self, kind: str) -> dict:
        """kind 'raw' -> best_preds.npz, 'ema' -> best_ema_preds.npz (loaded once, read-only)."""
        if kind not in self._preds:
            fn = "best_preds.npz" if kind == "raw" else "best_ema_preds.npz"
            with np.load(self.dir / fn) as z:
                self._preds[kind] = {k: z[k] for k in z.files}
        return self._preds[kind]


def load_runs(base: Path) -> dict[tuple[str, int], Run]:
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            d = base / "checkpoints" / f"gps_conf_{arm}_ep100_molpcba" / f"seed{seed}"
            if (d / "progress.json").exists():
                runs[(arm, seed)] = Run(arm, seed, d, json.loads((d / "progress.json").read_text()))
    return runs


def prereg(base: Path, arm: str) -> dict:
    return json.loads((base / "outputs" / f"gps_conf_{arm}_ep100_molpcba" / "prereg.json").read_text())


# ----------------------------------------------------------------------------------------- metrics
def task_ap(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-task AP with the official OGB rule: labelled molecules only, tasks with both classes (else NaN)."""
    from sklearn.metrics import average_precision_score
    out = np.full(y.shape[1], np.nan)
    for t in range(y.shape[1]):
        yt = y[:, t]
        if np.sum(yt == 1) > 0 and np.sum(yt == 0) > 0:
            lab = yt == yt
            out[t] = average_precision_score(yt[lab], s[lab, t])
    return out


def ogb_ap(y: np.ndarray, s: np.ndarray) -> float:
    """Macro AP from the official evaluator, ogb.graphproppred.Evaluator('ogbg-molpcba')."""
    from ogb.graphproppred import Evaluator
    return float(Evaluator("ogbg-molpcba").eval({"y_true": y, "y_pred": s})["ap"])


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))       # stable for large |z|


# ----------------------------------------------------------------------------------------- statistics
def sample_sd(x) -> float:
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1)) if x.size > 1 else float("nan")


def t_interval(d, conf: float = 0.95) -> dict:
    """Mean, sample SD, 95% t-interval (df n-1), paired t statistic and two-sided p of differences d."""
    d = np.asarray(d, float)
    n = d.size
    m, sd = float(d.mean()), sample_sd(d)
    se = sd / math.sqrt(n)
    tc = stats.t.ppf(0.5 + conf / 2, n - 1)
    t = m / se if se > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(t), n - 1)) if se > 0 else float("nan")
    return dict(n=n, mean=m, sd=sd, se=se, lo=m - tc * se, hi=m + tc * se, t=t, p=p, positive=int((d > 0).sum()))


def mean_ci(x, conf: float = 0.95) -> tuple[float, float, float]:
    r = t_interval(x, conf)
    return r["mean"], r["lo"], r["hi"]


def detectable_difference(sd: float, n: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Smallest true mean difference detectable with `power` by a two-sided paired t-test on n seeds (df n-1)."""
    from scipy.optimize import brentq
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)

    def pw(delta):
        nc = delta / (sd / math.sqrt(n))
        v = stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        return 1.0 if not np.isfinite(v) else float(v)      # the nct routines return NaN only far beyond 80% power

    hi = sd
    while pw(hi) < power:                                    # smallest bracket that contains the root
        hi *= 1.5
    return float(brentq(lambda dl: pw(dl) - power, 1e-12, hi, xtol=1e-12))


def results_table(runs: dict) -> dict:
    """{(arm, seed): dict(raw_epoch, raw_val, raw_test, ema_epoch, ema_val, ema_test)} from `final` (1-based epochs)."""
    out = {}
    for (arm, seed), r in runs.items():
        fr, fe = r.final("raw"), r.final("ema")
        out[(arm, seed)] = dict(raw_epoch=fr["epoch_1based"], raw_val=fr["val_ap"], raw_test=fr["test_ap"],
                                ema_epoch=fe["epoch_1based"], ema_val=fe["val_ap"], ema_test=fe["test_ap"])
    return out


def paired(res: dict, a: str, b: str, key: str) -> np.ndarray:
    return np.array([res[(a, s)][key] - res[(b, s)][key] for s in SEEDS])
