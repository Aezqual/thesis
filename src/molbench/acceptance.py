"""Pre-training acceptance checks; test models never become experiment models.

Neural functions require real PyTorch. Their execution is deferred explicitly when
PyTorch is absent. No synthetic score or probe duration is a benchmark result or
an epoch-time estimate. Real-data probes access only training/validation splits.
"""
from __future__ import annotations

import contextlib
import gc
import io
import time
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

from .common import Budget, BudgetExpired, SEEDS, digest, environment, json_write, local_metrics


def probe_batches(cache, config):
    """Select real packed batches at size extremes for each requested split."""
    from .train import batches_for
    selected = {}
    edge_counts = np.diff(cache.edge_ptr) if hasattr(cache, "edge_ptr") else np.zeros(cache.meta["n"])
    for split in ("train", "valid"):
        candidates = []
        for seed in (SEEDS if split == "train" else (0,)):
            candidates.extend(batches_for(cache, cache.splits[split], config, seed, 0))
        if not candidates:
            raise ValueError(f"No {split} batches available for acceptance checks")
        size = lambda ids: int(np.asarray(cache.counts)[ids].sum()) if hasattr(cache, "counts") else len(ids)
        edges = lambda ids: int(edge_counts[ids].sum())
        pair_cost = lambda ids: len(ids) * int(min(128, np.max(cache.counts[ids])))**2 if hasattr(cache, "counts") else len(ids)
        extremes = [candidates[0], max(candidates, key=len), max(candidates, key=size),
                    max(candidates, key=edges), max(candidates, key=pair_cost)]
        if hasattr(cache, "counts"):
            largest = max(candidates, key=lambda ids: int(cache.counts[ids].max()))
            extremes.append(largest)
        seen, chosen = set(), []
        for ids in extremes:
            key = tuple(int(i) for i in ids)
            if key not in seen:
                seen.add(key)
                chosen.append(np.asarray(ids, dtype=np.int64))
        selected[split] = chosen
    return selected


def hardware_preflight(job, seconds):
    """Exercise the actual configured model/batches in a separate GPU worker."""
    import torch
    from .data import Cache
    from .models import make_model
    from .numerics import numeric_state, safe_training_step
    from .train import seed_everything, input_batch, predict

    budget = Budget(seconds)
    cfg, dataset = job["config"], job["dataset"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not job.get("allow_cpu", False):
        raise RuntimeError("Neural acceptance checks require a Kaggle GPU; training has not started")
    cache = Cache(job["cache_root"], dataset)
    seed_everything(28)
    report = {"kind": "untrained model acceptance probes, not benchmark results", "dataset": dataset,
              "model": cfg["model"], "config_sha256": digest(cfg), "device": str(device),
              "environment": environment(), "status": "running", "batches": [],
              "no_test_rows_accessed": True}
    destination = Path(job["results_root"]).parent / "molbench_session" / "hardware_checks" / f"{dataset}_{digest(cfg)[:16]}.json"
    started = time.monotonic()
    model = optimizer = scaler = inp = y = None
    try:
        probes = probe_batches(cache, cfg)
        budget.check(120)
        model = make_model(cfg, cache.meta["tasks"]).to(device)
        pos = np.asarray(cache.meta["train_positive"])
        observed = np.asarray(cache.meta["train_observed"])
        prior = torch.as_tensor(np.log((pos + 1) / (observed - pos + 1)), device=device)
        with torch.no_grad():
            if cfg.get("initialize_prior", True) and getattr(model, "task_readout", None) is not None:
                model.task_readout.bias.copy_(prior)
            if cfg.get("initialize_prior", True) and isinstance(model.head[-1], torch.nn.Linear):
                model.head[-1].bias.copy_(prior)
        positive_weight = (torch.as_tensor(np.sqrt((observed-pos) / np.maximum(pos, 1)), dtype=torch.float32, device=device)
                           if cfg["pos_weight"] == "sqrt" else None)
        if positive_weight is not None and "config_revision" not in cfg:
            positive_weight = positive_weight.clamp(1, 10)
        opt_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[cfg.get("optimizer", "AdamW")]
        optimizer = opt_class(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg["amp"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        counters = numeric_state()
        for split, batches in probes.items():
            for ids in batches:
                budget.check(120)
                tick = time.monotonic()
                detail = {"split": split, "graphs": len(ids), "dataset_indices": ids.tolist(),
                          "nodes": int(cache.counts[ids].sum()), "max_molecule_nodes": int(cache.counts[ids].max())}
                if split == "train":
                    model.train()
                    inp = input_batch(cache, ids, cfg, device)
                    y = torch.as_tensor(np.array(cache.labels[ids]), dtype=torch.float32, device=device)
                    if torch.isfinite(y).any():
                        # Use the configured numerical limit, including legitimate AMP scale reductions.
                        while True:
                            budget.check(120)
                            outcome = safe_training_step(model, optimizer, scaler, inp, y, cfg, device,
                                                         counters, indices=ids, pos_weight=positive_weight)
                            if outcome["updated"]:
                                break
                    else:
                        detail["update"] = "no observed labels in this probe; trainer also skips this update"
                    inp = y = None
                    optimizer.zero_grad(set_to_none=True)
                else:
                    probabilities = predict(model, cache, ids, cfg, device, budget, reserve_seconds=120)
                    assert probabilities.shape == (len(ids), cache.meta["tasks"])
                    assert np.isfinite(probabilities).all()
                    del probabilities
                if device.type == "cuda":
                    torch.cuda.synchronize()
                detail["probe_seconds"] = time.monotonic() - tick
                report["batches"].append(detail)
        report.update(status="passed", numerics=counters, parameters=sum(p.numel() for p in model.parameters()))
        if device.type == "cuda":
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        print(f"Hardware preflight passed: {dataset} {cfg['model']} hidden={cfg['hidden']} "
              f"layers={cfg['layers']}; {len(report['batches'])} real packed batches; "
              f"peak allocated bytes={report.get('peak_allocated_bytes', 'CPU')}. "
              "Probe weights discarded; no epoch-time or score claim.", flush=True)
    except BudgetExpired:
        report["status"] = "paused"
        raise
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["probe_seconds"] = time.monotonic() - started
        json_write(destination, report)
        model = optimizer = scaler = inp = y = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


def trajectory_checks():
    """Real neural trainer on CPU: uninterrupted versus two interruption points.

Reduced synthetic G01 instances exercise dropout, BatchNorm, masked losses, the
optimizer/scaler/scheduler and actual checkpoint/RNG restoration. This proves no
GPU bitwise equivalence and does not exercise full-data convergence.
    """
    import torch
    from . import train as trainer
    from .models import candidate_configs
    from .selftest import synthetic_graph
    from .data import FP_DIM

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
        if isinstance(left, np.ndarray):
            return np.array_equal(left, right, equal_nan=True)
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
        if isinstance(left, (list, tuple)):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        return left == right

    class Fixture:
        def __init__(self, tasks):
            self.graphs = [synthetic_graph(1 + i % 7, i + 4) for i in range(32)]
            self.counts = np.array([len(g["x"]) for g in self.graphs])
            self.labels = np.tile((np.arange(32) % 2)[:, None], (1, tasks)).astype(np.float32)
            if tasks > 1:
                self.labels[::5, 1:] = np.nan
            self.splits = {"train": np.arange(16), "valid": np.arange(16, 24), "test": np.arange(24, 32)}
            self.fp = np.zeros((32, FP_DIM), dtype=np.uint8)
            train_y = self.labels[self.splits["train"]]
            self.meta = {"n": 32, "tasks": tasks, "cache_sha256": f"SYNTHETIC_TRAJECTORY_{tasks}",
                         "train_positive": np.nansum(train_y, axis=0),
                         "train_observed": np.isfinite(train_y).sum(0),
                         "large_graphs_gt96": 0, "large_graphs_gt128": 0}

        def graph(self, i):
            return dict(self.graphs[i], id=int(i))

    def reference(dataset, labels, p):
        result = local_metrics(labels, p)
        key = "rocauc" if dataset == "ogbg-molhiv" else "ap"
        return dict(result, primary=result[key], primary_metric=key)

    original_step, original_predict, original_budget = trainer.safe_training_step, trainer.predict, trainer.Budget
    rows = []
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with tempfile.TemporaryDirectory(prefix="molbench_neural_acceptance_") as temporary, \
             mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch.object(trainer, "evaluate", side_effect=reference), \
             contextlib.redirect_stdout(io.StringIO()):
            base = Path(temporary)
            for model_name in ("g01_bondgate_jk", "g06_latent_relay"):
                for dataset, tasks in (("ogbg-molhiv", 1), ("ogbg-molpcba", 128)):
                    fixture = Fixture(tasks)
                    cfg = dict(candidate_configs(model_name, dataset)[0], hidden=16, layers=1,
                               batch_size=4, max_nodes=64, amp=False, max_epochs=3, min_epochs=3,
                               cosine_t_max=2, patience=20, warmup_epochs=1 if model_name == "g06_latent_relay" else 0)
                    with mock.patch.object(trainer, "Cache", return_value=fixture):
                        for seed in SEEDS:
                            job = {"config": cfg, "dataset": dataset, "seed": seed, "cache_root": str(base / "cache"), "allow_cpu": True}
                            whole_root = base / f"whole_{model_name}_{tasks}_{seed}"
                            trainer.neural_train(dict(job, results_root=str(whole_root)), 100000)
                            whole_path = trainer.run_directory(whole_root, dataset, cfg, seed)
                            whole = trainer.load_latest_checkpoint(whole_path)
                            for location in ("training", "validation"):
                                progress = {"updates": 0, "valid_checks": 0, "phase": "training", "fired": False}
                                partial_root = base / f"partial_{model_name}_{tasks}_{seed}_{location}"

                                def counted_step(*args, **kwargs):
                                    value = original_step(*args, **kwargs)
                                    progress["updates"] += int(value["updated"])
                                    return value

                                def counted_predict(*args, **kwargs):
                                    progress["phase"] = "validation"
                                    try:
                                        return original_predict(*args, **kwargs)
                                    finally:
                                        progress["phase"] = "training"

                                class InterruptBudget(original_budget):
                                    def check(self, reserve=30):
                                        if progress["phase"] == "validation":
                                            progress["valid_checks"] += 1
                                        trigger = (progress["updates"] >= 2 if location == "training" else progress["valid_checks"] >= 2)
                                        if not progress["fired"] and trigger:
                                            progress["fired"] = True
                                            raise BudgetExpired("synthetic trajectory interruption")
                                        return super().check(reserve)

                                with mock.patch.object(trainer, "Budget", InterruptBudget), \
                                     mock.patch.object(trainer, "safe_training_step", side_effect=counted_step), \
                                     mock.patch.object(trainer, "predict", side_effect=counted_predict):
                                    result = trainer.neural_train(dict(job, results_root=str(partial_root)), 100000)
                                assert result == "paused" and progress["fired"]
                                partial_path = trainer.run_directory(partial_root, dataset, cfg, seed)
                                paused = trainer.load_latest_checkpoint(partial_path)
                                assert paused["epoch"] == 0 and paused["next_batch"] > 0
                                # Real coherent directory copy into the next session's output root.
                                from .session_restore import restore_runs
                                resumed_root = base / f"resumed_{model_name}_{tasks}_{seed}_{location}"
                                restore_runs([partial_root], resumed_root, {"runs": [], "plans": [], "queues": []})
                                trainer.neural_train(dict(job, results_root=str(resumed_root)), 100000)
                                resumed_path = trainer.run_directory(resumed_root, dataset, cfg, seed)
                                resumed = trainer.load_latest_checkpoint(resumed_path)
                                for field in ("model", "optimizer", "scheduler", "scaler", "rng", "epoch", "next_batch",
                                              "total_steps", "stale", "best", "running_loss", "running_labeled", "numerics"):
                                    assert equal(whole[field], resumed[field]), f"Trajectory mismatch: {dataset} seed={seed} {location} {field}"
                                with np.load(whole_path / "valid_predictions.npz") as a, np.load(resumed_path / "valid_predictions.npz") as b:
                                    assert np.array_equal(a["y_pred"], b["y_pred"])
                                rows.append({"model": model_name, "tasks": tasks, "seed": seed, "pause": location, "status": "passed"})
    finally:
        torch.set_num_threads(old_threads)
    return {"device": "CPU", "synthetic_only": True, "cases": rows,
            "coverage": "actual neural_train, dropout/BN, all optimizer/scheduler/RNG state and selected predictions",
            "gpu_trajectory_equivalence": "not tested by this CPU check"}
