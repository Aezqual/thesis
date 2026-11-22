"""Masked, task-wise classical baselines with per-task/iteration checkpoints."""
from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import (Budget, BudgetExpired, SCHEMA, assert_training_open, digest,
                     environment, evaluate, json_read, json_write, resume_source_matches)
from .data import Cache
from .session_restore import validate_run_artifacts

ML_MODELS = ("ml_logistic", "ml_random_forest", "ml_xgboost")


def candidate_configs(model, dataset):
    base = {"model": model, "alpha": 0.0001, "l1_ratio": 0.05, "class_weight": "none",
            "max_depth": 5, "min_samples_leaf": 1, "lr": 0.05, "n_jobs": 2,
            "max_units": 30 if model == "ml_logistic" else (20 if model == "ml_xgboost" else
                          (20 if dataset == "ogbg-molhiv" else 8)),
            "patience": 5, "unit_size": 1 if model == "ml_logistic" else 20}
    if model == "ml_logistic":
        other = dict(base, alpha=0.00001, l1_ratio=0.15, class_weight="sqrt")
    elif model == "ml_random_forest":
        other = dict(base, min_samples_leaf=2, class_weight="balanced_subsample")
    else:
        other = dict(base, max_depth=8, class_weight="sqrt")
    return [base, other]


class ConstantModel:
    def __init__(self, probability):
        self.probability = float(probability)

    def predict_proba(self, x):
        p = np.full(x.shape[0], self.probability)
        return np.column_stack([1 - p, p])


def save_joblib(obj, path):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    joblib.dump(obj, temp, compress=0)
    os.replace(temp, path)


def features(cache, budget=None):
    blocks = []
    for i in range(0, cache.meta["n"], 8192):
        if budget:
            budget.check(45)
        blocks.append(sparse.csr_matrix(np.asarray(cache.fp[i:i + 8192], dtype=np.float32)))
    return sparse.vstack(blocks, format="csr")


def probabilities(model, x):
    if model.__class__.__name__ == "Booster":
        import xgboost as xgb
        return model.predict(xgb.DMatrix(x)).astype(np.float32)
    return model.predict_proba(x)[:, 1].astype(np.float32)


def task_metric(dataset, truth, prediction):
    if not ((truth == 1).any() and (truth == 0).any()):
        return None
    function = roc_auc_score if dataset == "ogbg-molhiv" else average_precision_score
    return float(function(truth, prediction))


def train(job, seconds):
    from .train import run_directory, save_predictions
    dataset, config, seed = job["dataset"], job["config"], int(job["seed"])
    assert_training_open(job["results_root"], dataset)
    path = run_directory(job["results_root"], dataset, config, seed)
    if (path / "run.json").is_file():
        validate_run_artifacts(path)
    if (path / "status.json").exists() and json_read(path / "status.json")["status"] == "complete":
        return
    path.mkdir(parents=True, exist_ok=True)
    tasks_dir = path / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    budget = Budget(seconds)
    cache = Cache(job["cache_root"], dataset)
    started, env = time.monotonic(), environment()
    if (path / "run.json").exists():
        previous = json_read(path / "run.json")
        if previous["config"] != config or previous["cache_sha256"] != cache.meta["cache_sha256"]:
            raise ValueError("Resume configuration or dataset changed")
        if previous["environment"]["packages"] != env["packages"] or not resume_source_matches(previous["environment"], env):
            raise RuntimeError("Restore the original code/package versions before resuming")
    json_write(path / "run.json", {"schema": SCHEMA, "dataset": dataset, "model": config["model"],
               "seed": seed, "config": config, "config_sha256": digest(config), "environment": env,
               "cache_sha256": cache.meta["cache_sha256"], "external_data": False,
               "test_used_for_training_or_selection": False, "parameters": None,
               "missing_labels": "Independent observed-label task fits; NaNs never converted to negatives"})
    progress_file = path / "progress.json"
    progress = json_read(progress_file) if progress_file.exists() else {
        "task": 0, "unit": 0, "best": -1.0, "stale": 0, "training_seconds": 0.0, "history": []}
    elapsed_before = progress["training_seconds"]

    def save_progress(status):
        progress["training_seconds"] = elapsed_before + time.monotonic() - started
        json_write(progress_file, progress)
        json_write(path / "history.json", progress["history"])
        json_write(path / "status.json", {"status": status, "tasks_completed": progress["task"],
                   "tasks_total": cache.meta["tasks"], "training_seconds": progress["training_seconds"]})

    try:
        x = features(cache, budget)
        tr_idx, va_idx = cache.splits["train"], cache.splits["valid"]
        for task in range(progress["task"], cache.meta["tasks"]):
            budget.check(60)
            train_y = np.asarray(cache.labels[tr_idx, task])
            valid_y = np.asarray(cache.labels[va_idx, task])
            tr_mask, va_mask = np.isfinite(train_y), np.isfinite(valid_y)
            tx, ty = x[tr_idx[tr_mask]], train_y[tr_mask].astype(int)
            vx, vy = x[va_idx[va_mask]], valid_y[va_mask].astype(int)
            final_path = tasks_dir / f"task_{task:03d}.joblib"
            latest = tasks_dir / f"task_{task:03d}_latest.joblib"
            best_path = tasks_dir / f"task_{task:03d}_best.joblib"
            if np.unique(ty).size < 2:
                model = ConstantModel((ty.sum() + 1) / (len(ty) + 2))
                save_joblib(model, final_path)
                progress.update(task=task + 1, unit=0, best=-1.0, stale=0)
                save_progress("running")
                continue
            model = None
            if latest.exists():
                snapshot = joblib.load(latest)  # Own checkpoint only.
                if snapshot["progress"]["task"] != task:
                    raise ValueError("ML checkpoint task mismatch")
                if snapshot["progress"]["unit"] < progress["unit"]:
                    raise ValueError("Progress is ahead of its model snapshot; restore the complete output directory")
                progress = snapshot["progress"]
                elapsed_before = max(elapsed_before, progress["training_seconds"])
                model = snapshot["model"]
            positive_weight = float(np.sqrt((ty == 0).sum() / max((ty == 1).sum(), 1)).clip(1, 10))
            for unit in range(progress["unit"], config["max_units"]):
                if progress["stale"] >= config["patience"]:
                    break  # A stopping snapshot may have committed immediately before an interruption.
                budget.check(60)
                if config["model"] == "ml_logistic":
                    if model is None:
                        model = SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=config["alpha"],
                                              l1_ratio=config["l1_ratio"], average=True, random_state=seed)
                    rng = np.random.default_rng(np.random.SeedSequence([seed, task, unit]))
                    order = rng.permutation(len(ty))
                    # An interrupted unit is replayed from its last complete checkpoint.
                    for start in range(0, len(order), 8192):
                        budget.check(35)
                        rows = order[start:start + 8192]
                        weight = np.where(ty[rows] == 1, positive_weight, 1.0) if config["class_weight"] == "sqrt" else None
                        model.partial_fit(tx[rows], ty[rows], classes=np.array([0, 1]), sample_weight=weight)
                elif config["model"] == "ml_random_forest":
                    if model is None:
                        model = RandomForestClassifier(n_estimators=config["unit_size"], warm_start=True,
                                  max_features="sqrt", min_samples_leaf=config["min_samples_leaf"],
                                  class_weight=None if config["class_weight"] == "none" else "balanced_subsample",
                                  random_state=seed, n_jobs=config["n_jobs"])
                    model.set_params(n_estimators=(unit + 1) * config["unit_size"])
                    model.fit(tx, ty)
                else:
                    import xgboost as xgb
                    params = {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu",
                              "max_depth": config["max_depth"], "eta": config["lr"], "subsample": 0.8,
                              "colsample_bytree": 0.7, "seed": seed, "seed_per_iteration": True,
                              "nthread": config["n_jobs"],
                              "scale_pos_weight": positive_weight if config["class_weight"] == "sqrt" else 1}
                    model = xgb.train(params, xgb.DMatrix(tx, label=ty),
                                      num_boost_round=config["unit_size"], xgb_model=model)
                prediction = probabilities(model, vx) if len(vy) else np.array([], dtype=np.float32)
                score = task_metric(dataset, vy, prediction)
                # Ineligible validation tasks use the fixed training budget, not fake AP=0.
                improved = score is None or score > progress["best"]
                if improved:
                    save_joblib(model, best_path)
                    progress["best"], progress["stale"] = (score if score is not None else -1.0), 0
                else:
                    progress["stale"] += 1
                progress["unit"] = unit + 1
                progress["history"].append({"task": task, "unit": unit + 1, "valid_primary": score,
                      "training_seconds": elapsed_before + time.monotonic() - started})
                progress["training_seconds"] = elapsed_before + time.monotonic() - started
                # Store model AND next-unit/RNG schedule position atomically. This prevents
                # double-updating an SGD epoch if a hard kill occurs between two file writes.
                save_joblib({"model": model, "progress": progress}, latest)
                save_progress("running")
                if score is not None and progress["stale"] >= config["patience"]:
                    break
            # Current candidate's best validation-selected iteration, for this task.
            if not best_path.exists():
                raise RuntimeError("No valid task checkpoint was produced")
            save_joblib(joblib.load(best_path), final_path)
            progress.update(task=task + 1, unit=0, best=-1.0, stale=0)
            save_progress("running")
            print(f"{dataset} {config['model']} seed={seed}: task {task + 1}/{cache.meta['tasks']}", flush=True)
        pred = np.empty((len(va_idx), cache.meta["tasks"]), dtype=np.float32)
        for task in range(cache.meta["tasks"]):
            budget.check(25)
            pred[:, task] = probabilities(joblib.load(tasks_dir / f"task_{task:03d}.joblib"), x[va_idx])
        metrics = evaluate(dataset, np.asarray(cache.labels[va_idx]), pred)
        save_predictions(path / "valid_predictions.npz", va_idx, cache.labels[va_idx], pred,
                         dataset, seed, digest(config))
        json_write(path / "valid_metrics.json", metrics)
        save_progress("complete")
    except BudgetExpired:
        save_progress("paused")
        print("ML task checkpoints saved; resume this notebook.", flush=True)
    except BaseException:
        save_progress("failed")
        raise


def test(run_path, cache_root, seconds):
    from .train import save_predictions
    path = Path(run_path)
    run = json_read(path / "run.json")
    cache = Cache(cache_root, run["dataset"])
    if json_read(path / "status.json")["status"] != "complete":
        raise ValueError("Cannot test a partial multi-assay model")
    budget = Budget(seconds)
    x = features(cache, budget)
    ids = cache.splits["test"]
    pred = np.empty((len(ids), cache.meta["tasks"]), dtype=np.float32)
    for t in range(cache.meta["tasks"]):
        budget.check(20)
        model = joblib.load(path / "tasks" / f"task_{t:03d}.joblib")
        pred[:, t] = probabilities(model, x[ids])
    metrics = evaluate(run["dataset"], np.asarray(cache.labels[ids]), pred)
    save_predictions(path / "test_predictions.npz", ids, cache.labels[ids], pred,
                     run["dataset"], run["seed"], run["config_sha256"])
    json_write(path / "test_metrics.json", metrics)
    return metrics
