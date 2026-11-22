from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

SEEDS = (28, 87, 11)
DATASETS = {
    "ogbg-molhiv": {"n": 41127, "tasks": 1, "metric": "rocauc"},
    "ogbg-molpcba": {"n": 437929, "tasks": 128, "metric": "ap"},
}
SCHEMA = "molbench-v1"


class BudgetExpired(Exception):
    pass


class Budget:
    def __init__(self, seconds: float):
        self.started = time.monotonic()
        self.deadline = self.started + max(0.0, seconds)

    def remaining(self):
        return max(0.0, self.deadline - time.monotonic())

    def check(self, reserve=30):
        if self.remaining() < reserve:
            raise BudgetExpired("Session budget reached; preserve outputs and resume.")


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_digest():
    base = Path(__file__).parent
    return digest({p.name: file_digest(p) for p in sorted(base.glob("*.py"))})


def resume_source_matches(previous, current):
    """Accept identical code or an exact audited delivered-version transition.

    The JSON certificate records exact whole-package fingerprints, not a wildcard
    exemption for model or training edits. The actual current fingerprint is still
    saved in every environment record. Package/config/cache checks stay at callers.
    """
    old, new = previous.get("source_sha256"), current.get("source_sha256")
    if not old or not new:
        return False
    history = list(previous.get("resume_source_transitions", []))
    if old == new:
        if history:
            current["resume_source_transitions"] = history
        return True
    certificate = Path(__file__).with_name("resume_compatibility.json")
    if not certificate.is_file():
        return False
    approved = json_read(certificate)
    schema = approved.get("schema")
    sources = ([approved.get("from_source_sha256")] if schema == "molbench-resume-compatibility-v1"
               else approved.get("from_source_sha256", []) if schema == "molbench-resume-compatibility-v2" else [])
    if not isinstance(sources, list) or old not in sources or approved.get("to_source_sha256") != new:
        return False
    event = {"from_source_sha256": old, "to_source_sha256": new,
             "reason": approved["reason"]}
    if event not in history:
        history.append(event)
    current["resume_source_transitions"] = history
    print("Verified delivered-version source compatibility: model, optimizer and schedule state retained. "
          + approved["reason"], flush=True)
    return True


def environment():
    names = ("numpy", "pandas", "scipy", "scikit-learn", "torch", "torch-geometric", "ogb", "rdkit", "xgboost")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "packages": versions, "cpu_count": os.cpu_count(), "source_sha256": source_digest()}
    try:
        import torch
        result.update(cuda=torch.version.cuda, gpu=(torch.cuda.get_device_name(0)
                      if torch.cuda.is_available() else None))
    except ImportError:
        result.update(cuda=None, gpu=None)
    return result


def assert_split_integrity(splits, n):
    for name in ("train", "valid", "test"):
        idx = np.asarray(splits[name])
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) == 0:
            raise ValueError(f"Invalid {name} indices")
    all_idx = np.concatenate([splits[k] for k in ("train", "valid", "test")])
    if len(all_idx) != n or not np.array_equal(np.sort(all_idx), np.arange(n)):
        raise ValueError("Official split must be disjoint and cover every molecule exactly once")


def validate_predictions(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 2 or y.shape != p.shape:
        raise ValueError(f"Expected aligned (molecules,tasks) arrays, got {y.shape}, {p.shape}")
    if np.isinf(y).any():
        raise ValueError("Missing labels must be NaN, not infinity")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Predictions must be finite probabilities in [0,1]")
    observed = y[np.isfinite(y)]
    if not np.isin(observed, [0, 1]).all():
        raise ValueError("Observed labels must be binary; missing labels remain NaN")


def local_metrics(y, p):
    """Reference checks only; the primary score comes from OGB's Evaluator."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    validate_predictions(y, p)
    aucs, aps, task_rows = [], [], []
    for t in range(y.shape[1]):
        mask = np.isfinite(y[:, t])
        truth = y[mask, t]
        if not ((truth == 0).any() and (truth == 1).any()):
            task_rows.append({"task": t, "n_labeled": int(mask.sum()), "ap": None, "rocauc": None})
            continue
        ap = float(average_precision_score(truth, p[mask, t]))
        auc = float(roc_auc_score(truth, p[mask, t]))
        aps.append(ap)
        aucs.append(auc)
        task_rows.append({"task": t, "n_labeled": int(mask.sum()), "ap": ap, "rocauc": auc})
    if not aps:
        raise ValueError("No task with both classes is available for evaluation")
    return {"ap": float(np.mean(aps)), "rocauc": float(np.mean(aucs)),
            "eligible_tasks": len(aps), "per_task": task_rows}


def evaluate(dataset, y, p):
    from ogb.graphproppred import Evaluator
    scores = local_metrics(y, p)
    metric = DATASETS[dataset]["metric"]
    official = float(Evaluator(name=dataset).eval({"y_true": y, "y_pred": p})[metric])
    if not np.isclose(official, scores[metric], atol=1e-10):
        raise AssertionError("Local reference and official OGB evaluator disagree")
    scores.update(primary_metric=metric, primary=official, evaluator="ogb.Evaluator")
    return scores


def assert_training_open(root, dataset):
    lock = Path(root) / dataset / "experiment_lock.json"
    if lock.exists():
        raise RuntimeError("This experiment was frozen for final test evaluation. Do not tune it further. "
                           "Use a separate, clearly disclosed follow-up experiment for new research.")
