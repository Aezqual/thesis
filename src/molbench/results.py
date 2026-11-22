"""Validation-only selection, explicit test release, and inert result import."""
from __future__ import annotations

import itertools
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DATASETS, SCHEMA, SEEDS, BudgetExpired, digest, evaluate, file_digest, json_read, json_write


def summaries(root, include_partial=False):
    rows = []
    for path in sorted(Path(root).rglob("run.json")):
        run = json_read(path)
        folder = path.parent
        if run.get("schema") != SCHEMA:
            continue
        status = json_read(folder / "status.json") if (folder / "status.json").exists() else {"status": "pending"}
        if status["status"] != "complete" and not include_partial:
            continue
        metrics = {s: json_read(folder / f"{s}_metrics.json") if (folder / f"{s}_metrics.json").exists() else {}
                   for s in ("valid", "test")}
        history = json_read(folder / "history.json") if (folder / "history.json").exists() else []
        if run["model"].startswith("ml_") and history:
            # Compact embedded cell output: final recorded step of each assay.
            last = {step["task"]: step for step in history}
            history = list(last.values())
        rows.append({"dataset": run["dataset"], "model": run["model"], "seed": int(run["seed"]),
                     "config_sha256": run["config_sha256"], "config": run["config"],
                     "status": status["status"], "epochs_completed": status.get("epochs_completed", 0),
                     "tasks_completed": status.get("tasks_completed"),
                     "skipped_batches": status.get("skipped_batches", 0),
                     "numeric_counters": status.get("numerics", {}),
                     "schedule_policy": status.get("schedule_policy", run.get("schedule_policy")),
                     "migrations": run.get("migrations", []),
                     "training_seconds": status.get("training_seconds", 0),
                     "parameters": run.get("parameters"), "run_path": str(folder.resolve()),
                     "valid_primary": metrics["valid"].get("primary"), "test_primary": metrics["test"].get("primary"),
                     "metric": DATASETS[run["dataset"]]["metric"], "history": history,
                     "source_sha256": run["environment"].get("source_sha256") if "environment" in run else None})
    return deduplicate(rows)


def deduplicate(rows):
    index = {}
    for row in rows:
        key = (row["dataset"], row["model"], row["config_sha256"], row["seed"])
        old = index.get(key)
        if old:
            if old["status"] == row["status"] == "complete":
                for metric in ("valid_primary", "test_primary"):
                    a, b = old.get(metric), row.get(metric)
                    if a is not None and b is not None and not np.isclose(a, b, atol=1e-10, rtol=0):
                        raise ValueError(f"Conflicting complete records for {key}. Do not silently mix different runs.")
            rank = lambda r: (r["status"] == "complete", r.get("test_primary") is not None,
                              (Path(r.get("run_path", "")) / "valid_predictions.npz").is_file(),
                              r.get("training_seconds", 0), r.get("epochs_completed", 0))
            if rank(row) < rank(old):
                continue
        index[key] = row
    return list(index.values())


def comparison_table(rows):
    rows = deduplicate(rows)
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["model"], row["config_sha256"])
        grouped.setdefault(key, []).append(row)
    table = []
    for (dataset, model, config_hash), values in grouped.items():
        complete = [r for r in values if r["status"] == "complete"]
        seed_set = {r["seed"] for r in complete}
        valid = [r["valid_primary"] for r in complete if r["valid_primary"] is not None]
        test = [r["test_primary"] for r in complete if r["test_primary"] is not None]
        table.append({"dataset": dataset, "model": model, "config_sha256": config_hash,
                      "ablation": values[0]["config"].get("ablation", "none"),
                      "control_config_sha256": digest(dict(values[0]["config"], ablation="none")),
                      "metric": DATASETS[dataset]["metric"], "n_complete_seeds": len(complete),
                      "all_requested_seeds": seed_set == set(SEEDS), "n_test_seeds": len(test),
                      "valid_mean": float(np.mean(valid)) if valid else np.nan,
                      "valid_std": float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan,
                      "test_mean": float(np.mean(test)) if test else np.nan,
                      "test_std": float(np.std(test, ddof=1)) if len(test) > 1 else np.nan,
                      "total_training_hours": sum(r.get("training_seconds", 0) for r in values) / 3600,
                      "parameters": values[0].get("parameters"),
                      "total_skipped_batches": sum(r.get("skipped_batches", 0) for r in values)})
    if not table:
        return pd.DataFrame()
    return pd.DataFrame(table).sort_values(["dataset", "valid_mean"], ascending=[True, False])


def selected_models(root, dataset, require_all=True, model_scope=None):
    from .models import GNN_MODELS, NN_MODELS, ML_MODELS
    allowed = set((*ML_MODELS, *NN_MODELS, *GNN_MODELS))
    expected = allowed if model_scope is None else set(model_scope)
    if not expected or not expected <= allowed:
        raise ValueError("Select a nonempty subset of the 16 base models; reference controls stay separate")
    rows = [r for r in summaries(root, include_partial=True) if r["dataset"] == dataset
            and r["config"].get("ablation", "none") == "none"
            and r["model"] in expected]
    scopes = {p.stem: json_read(p)["config_sha256"]
              for p in (Path(root) / "_selection_scope" / dataset).glob("*.json")}
    rows = [r for r in rows if r["model"] not in scopes or r["config_sha256"] in scopes[r["model"]]]
    planned = []
    for plan_path in Path(root).glob("_plans/*.json"):
        planned.extend(j for j in json_read(plan_path) if j["dataset"] == dataset
                       and j["config"].get("ablation", "none") == "none"
                       and j["config"]["model"] in expected)
    planned = [j for j in planned if j["config"]["model"] not in scopes
               or digest(j["config"]) in scopes[j["config"]["model"]]]
    done = {(r["model"], r["config_sha256"], r["seed"]) for r in rows if r["status"] == "complete"}
    missing_jobs = [(j["config"]["model"], digest(j["config"]), j["seed"]) for j in planned
                    if (j["config"]["model"], digest(j["config"]), j["seed"]) not in done]
    if require_all and (missing_jobs or any(r["status"] != "complete" for r in rows)):
        raise RuntimeError("Finish every planned candidate/seed before final selection. Some jobs are incomplete.")
    table = comparison_table(rows)
    if table.empty:
        raise RuntimeError("No completed training results found")
    eligible = table[table.all_requested_seeds & (table.ablation == "none")]
    winners = eligible.sort_values(["valid_mean", "config_sha256"], ascending=[False, True]).groupby("model").head(1)
    if require_all and set(winners.model) != expected:
        raise RuntimeError(f"Missing three-seed model results: {sorted(expected - set(winners.model))}")
    result = {}
    for _, row in winners.iterrows():
        result[row.model] = sorted([r for r in rows if r["model"] == row.model
                                   and r["config_sha256"] == row.config_sha256
                                   and r["status"] == "complete"], key=lambda r: SEEDS.index(r["seed"]))
    return result


def load_prediction(path):
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k] for k in ("dataset_index", "y_true", "y_pred")}


def aligned(arrays):
    if not arrays:
        raise ValueError("No predictions")
    ref = arrays[0]
    for obj in arrays[1:]:
        if (not np.array_equal(ref["dataset_index"], obj["dataset_index"])
                or not np.array_equal(ref["y_true"], obj["y_true"], equal_nan=True)):
            raise ValueError("Molecule IDs, label masks or split labels do not align")
    return ref


def choose_ensemble(selected, dataset, scope="gnn_only", top_k=3, deadline=None):
    names = [name for name in selected if scope == "all" or name.startswith("g")]
    if scope not in ("gnn_only", "all"):
        raise ValueError("Ensemble scope must be gnn_only or all")
    names.sort(key=lambda name: (-np.mean([r["valid_primary"] for r in selected[name]]), name))
    names = names[:top_k]
    if not names:
        raise ValueError("No eligible ensemble members")
    per_seed = []
    for s in range(len(SEEDS)):
        arrays = [load_prediction(Path(selected[name][s]["run_path"]) / "valid_predictions.npz") for name in names]
        aligned(arrays)
        per_seed.append(arrays)
    best, trials = None, []
    for integer_weights in itertools.product(range(5), repeat=len(names)):
        if sum(integer_weights) != 4:
            continue
        weights = np.asarray(integer_weights, dtype=float) / 4
        scores = []
        for arrays in per_seed:
            if deadline is not None and deadline - time.monotonic() < 120:
                raise BudgetExpired("Ensemble search paused before test release; resume notebook 24")
            mixture = sum(w * a["y_pred"] for w, a in zip(weights, arrays))
            scores.append(evaluate(dataset, arrays[0]["y_true"], mixture)["primary"])
        trial = {"weights": dict(zip(names, weights.tolist())), "valid_mean": float(np.mean(scores)),
                 "valid_per_seed": scores}
        trials.append(trial)
        if best is None or trial["valid_mean"] > best["valid_mean"]:
            best = trial
    return {"scope": scope, "selection": best, "trials": trials,
            "protocol": "Same validation-selected global weights for all assays and all three independent seeds"}


def freeze_experiment(root, dataset, scope="gnn_only", deadline=None, model_scope=None):
    root = Path(root)
    lock_path = root / dataset / "experiment_lock.json"
    if lock_path.exists():
        old = json_read(lock_path)
        if model_scope is not None and set(old["selected"]) != set(model_scope):
            raise ValueError("Requested model scope differs from the frozen final selection")
        if old["ensemble"]["scope"] != scope:
            raise ValueError("Ensemble scope differs from the frozen selection")
        print(f"Using the existing immutable selection for {dataset}.")
        return json_read(lock_path)
    selected = selected_models(root, dataset, require_all=True, model_scope=model_scope)
    ensemble = choose_ensemble(selected, dataset, scope, deadline=deadline)
    compact = {}
    for model, rows in selected.items():
        compact[model] = [{"seed": r["seed"], "config_sha256": r["config_sha256"],
                           "relative_path": str(Path(r["run_path"]).relative_to(root.resolve())),
                           "valid_predictions_sha256": file_digest(Path(r["run_path"]) / "valid_predictions.npz")}
                          for r in rows]
    lock = {"schema": SCHEMA, "dataset": dataset, "seeds": list(SEEDS), "selected": compact,
            "ensemble": ensemble, "test_labels_used_for_selection": False,
            "three_seed_screening_not_official_ten_seed_submission": True}
    lock["selection_sha256"] = digest(lock)
    json_write(lock_path, lock)
    print(f"Frozen model/configuration/ensemble choices for {dataset}. No further tuning in this experiment.")
    return lock


def test_locked_run(run_path, cache_root, seconds):
    from .ml import ML_MODELS, test as ml_test
    from .train import neural_test
    path = Path(run_path).resolve()
    run = json_read(path / "run.json")
    # Expected layout: root/dataset/model/config/seed.
    dataset_dir = path.parents[2]
    lock = json_read(dataset_dir / "experiment_lock.json")
    matching = [r for r in lock["selected"].get(run["model"], []) if r["seed"] == run["seed"]
                and r["config_sha256"] == run["config_sha256"]]
    if len(matching) != 1:
        raise ValueError("This run is not part of the frozen validation-only selection")
    if file_digest(path / "valid_predictions.npz") != matching[0]["valid_predictions_sha256"]:
        raise ValueError("Validation predictions changed after the selection was frozen")
    if (path / "test_metrics.json").exists() and (path / "test_predictions.npz").exists():
        print("Existing final test result reused; not retraining or reselecting.")
        return json_read(path / "test_metrics.json")
    return (ml_test if run["model"] in ML_MODELS else neural_test)(path, cache_root, seconds)


def finalize(root, cache_root, datasets, deadline, release_test=False, scope="gnn_only", model_scope=None):
    from .orchestrate import worker
    if not release_test:
        print("Test labels remain unreleased. Set RELEASE_TEST=True only after finishing training/ablations.")
        return
    root = Path(root)
    for dataset in datasets:
        if deadline - time.monotonic() < 180:
            print("Not enough time for selection/final evaluation. Resume notebook 24.")
            return
        try:
            lock = freeze_experiment(root, dataset, scope, deadline=deadline, model_scope=model_scope)
        except BudgetExpired as error:
            print(str(error))
            return
        for entries in lock["selected"].values():
            for entry in entries:
                path = root / entry["relative_path"]
                if (path / "test_metrics.json").is_file() and (path / "test_predictions.npz").is_file():
                    continue
                seconds = deadline - time.monotonic() - 90
                if seconds < 150:
                    print("Final evaluation paused. Keep the selection lock and resume notebook 24.")
                    return
                outcome = worker({"action": "test", "run_path": str(path), "cache_root": str(cache_root)}, seconds)
                if outcome != "ok":
                    return
        save_ensemble_results(root, lock)


def save_ensemble_results(root, lock):
    from .train import save_predictions
    dataset = lock["dataset"]
    weights = {k: v for k, v in lock["ensemble"]["selection"]["weights"].items() if v > 0}
    model = "ensemble_" + lock["ensemble"]["scope"]
    config = {"model": model, "members": weights, "selection_sha256": lock["selection_sha256"]}
    config_hash = digest(config)
    for index, seed in enumerate(SEEDS):
        target = Path(root) / dataset / model / config_hash[:16] / f"seed_{seed}"
        target.mkdir(parents=True, exist_ok=True)
        json_write(target / "run.json", {"schema": SCHEMA, "dataset": dataset, "model": model,
                   "seed": seed, "config": config, "config_sha256": config_hash, "parameters": None,
                   "note": "Independent same-seed member ensemble, not an ensemble across all three seeds"})
        for split in ("valid", "test"):
            arrays = [load_prediction(Path(root) / lock["selected"][name][index]["relative_path"] /
                                      f"{split}_predictions.npz") for name in weights]
            ref = aligned(arrays)
            p = sum(w * obj["y_pred"] for w, obj in zip(weights.values(), arrays))
            metrics = evaluate(dataset, ref["y_true"], p)
            save_predictions(target / f"{split}_predictions.npz", ref["dataset_index"],
                             ref["y_true"], p, dataset, seed, config_hash)
            json_write(target / f"{split}_metrics.json", metrics)
        json_write(target / "status.json", {"status": "complete", "training_seconds": 0,
                                           "note": "Member costs recorded separately; no new model training"})


ABLATIONS = {
    "g01_bondgate_jk": ["no_jk", "no_virtual"], "g02_moment_router": ["no_moment_router"],
    "g03_atom_bond_dual": ["no_atom_feedback"], "g04_diffusion_mix": ["no_anchor"],
    "g05_ring_context": ["no_ring_context"], "g06_latent_relay": ["no_global"],
    "g07_bond_path_former": ["no_paths", "no_pair"], "g08_assay_queries": ["shared_readout"],
    "g09_triad_refiner": ["no_triangles", "no_pair"], "g10_recycle_triad": ["no_triangles", "no_recycling"],
}


def ablation_jobs(root, cache_root, datasets):
    jobs = []
    for dataset in datasets:
        selected = selected_models(root, dataset, require_all=True)
        candidates = [k for k in selected if k.startswith("g")]
        best = max(candidates, key=lambda k: np.mean([r["valid_primary"] for r in selected[k]]))
        base = selected[best][0]["config"]
        print(f"{dataset}: ablate validation-selected GNN {best}, holding other hyperparameters fixed.")
        for name in ABLATIONS[best]:
            for seed in SEEDS:
                jobs.append({"action": "train", "dataset": dataset, "config": dict(base, ablation=name),
                             "seed": seed, "cache_root": str(cache_root), "results_root": str(root), "allow_cpu": False})
    return jobs


def notebook_rows(path):
    notebook = json_read(path)
    rows = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            obj = output.get("data", {}).get("application/json")
            if isinstance(obj, dict) and obj.get("schema") == SCHEMA and obj.get("molbench_result_bundle"):
                rows.extend(obj.get("rows", []))
    return rows


def import_inputs(paths, import_root):
    """Reads notebook JSON, never executes uploaded notebook code or unpickles checkpoints."""
    rows = []
    import_root = Path(import_root)
    import_root.mkdir(parents=True, exist_ok=True)
    for source in map(Path, paths):
        if source.is_dir():
            rows.extend(summaries(source, include_partial=True))
        elif source.suffix == ".ipynb":
            rows.extend(notebook_rows(source))
        elif source.suffix == ".zip":
            target = import_root / file_digest(source)[:16]
            target.mkdir(exist_ok=True)
            with zipfile.ZipFile(source) as zf:
                if sum(i.file_size for i in zf.infolist()) > 20 * 1024**3:
                    raise ValueError("Archive is unusually large. Attach its result directory instead.")
                for item in zf.infolist():
                    destination = (target / item.filename).resolve()
                    if not destination.is_relative_to(target.resolve()):
                        raise ValueError("Unsafe path in ZIP")
                    if (item.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError("Symbolic links are not accepted")
                    if Path(item.filename).suffix in {".json", ".npz", ".csv"}:
                        zf.extract(item, target)
            rows.extend(summaries(target, include_partial=True))
        else:
            raise ValueError(f"Expected result folder, executed .ipynb or result .zip, got {source}")
    return deduplicate(rows)
