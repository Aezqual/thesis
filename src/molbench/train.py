from __future__ import annotations

import gc
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .common import (Budget, BudgetExpired, SCHEMA, assert_training_open, digest,
                     environment, evaluate, json_read, json_write, file_digest, resume_source_matches)
from .data import Cache, collate, graph_batches, to_device
from .models import GRAPH_MODELS as GNN_MODELS, make_model
from .numerics import numeric_state, safe_training_step
from .policy import schedule_policy, should_stop
from .logging_utils import get_logger
from .session_restore import persistence_checklist, require_restore, validate_run_artifacts


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # index_add/scatter on GPU can be nondeterministic. Report this; do not promise bitwise equality.
    torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": [torch.cuda.get_rng_state(0)] if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state(state["cuda"][0].cpu(), device=0)


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def trusted_load(path, device="cpu"):
    # Only use on this suite's OWN checkpoints. Pickle-based checkpoints are not safe from strangers.
    return torch.load(path, map_location=device, weights_only=False)


# This exact V4 source was inspected. Other source revisions remain rejected.
LEGACY_V4_SOURCE = "7d72f052293fdc32b7d33aa13a4bf602b1bd9393447566a9f2794ce0a2a20b5a"


def save_latest_checkpoint(state, path):
    """Two slots plus an atomic commit pointer retain the previous valid checkpoint."""
    path = Path(path)
    previous = json_read(path / "latest.json") if (path / "latest.json").exists() else {}
    generation = int(previous.get("generation", 0)) + 1
    name = f"latest.{generation % 2}.pt"
    state = dict(state, checkpoint_generation=generation)
    atomic_torch_save(state, path / name)
    pointer = {"file": name, "sha256": file_digest(path / name), "generation": generation,
               "epoch": state["epoch"], "next_batch": state["next_batch"],
               "total_steps": state["total_steps"], "status": state["status"]}
    json_write(path / "latest.json", pointer)
    return generation


def load_latest_checkpoint(path, device="cpu"):
    path = Path(path)
    if (path / "latest.json").exists():
        pointer = json_read(path / "latest.json")
        checkpoint = path / pointer["file"]
        if checkpoint.parent != path or file_digest(checkpoint) != pointer["sha256"]:
            raise RuntimeError("Committed checkpoint checksum mismatch; prior output was not overwritten")
        return trusted_load(checkpoint, device)
    if (path / "latest.pt").exists():
        return trusted_load(path / "latest.pt", device)
    return None


def run_directory(results_root, dataset, config, seed):
    return Path(results_root) / dataset / config["model"] / digest(config)[:16] / f"seed_{seed}"


def batches_for(cache, ids, config, seed, epoch):
    if config["model"] in GNN_MODELS:
        if config["model"] == "ref_gin_virtual":
            order = np.asarray(ids).copy()
            np.random.default_rng(np.random.SeedSequence([seed, epoch])).shuffle(order)
            batches = [order[i:i+config["batch_size"]] for i in range(0, len(order), config["batch_size"])]
            if len(batches) > 1 and len(batches[-1]) == 1:
                last = batches.pop()
                batches[-1] = np.concatenate([batches[-1], last])
            return batches
        return graph_batches(cache, ids, seed, epoch, config["batch_size"],
                             config["max_nodes"], config["pair_cells"])
    order = np.asarray(ids).copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    rng.shuffle(order)
    return [order[i:i + config["batch_size"]] for i in range(0, len(order), config["batch_size"])]


def input_batch(cache, indices, config, device):
    if config["model"] in GNN_MODELS:
        return to_device(collate(cache, indices, need_reverse=config["model"] == "g03_atom_bond_dual"), device)
    return torch.as_tensor(np.array(cache.fp[indices], dtype=np.float32), device=device)


def predict(model, cache, ids, config, device, budget=None, reserve_seconds=15):
    require_restore("prediction cache access")
    model.eval()
    ids = np.asarray(ids, dtype=np.int64)
    pred = np.empty((len(ids), cache.meta["tasks"]), dtype=np.float32)
    position = np.full(cache.meta["n"], -1, dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Prediction indices contain duplicate molecules")
    position[ids] = np.arange(len(ids))
    seen = np.zeros(len(ids), dtype=np.int64)
    with torch.inference_mode():
        for indices in batches_for(cache, ids, config, 0, 0):
            if budget:
                budget.check(reserve_seconds)
            batch = input_batch(cache, indices, config, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda" and config["amp"]):
                logits = model(batch)
            if not torch.isfinite(logits).all():
                with torch.autocast(device_type=device.type, enabled=False):
                    logits = model(batch)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite evaluation logits even in FP32; no molecules were omitted")
                get_logger().warning("Evaluation batch recovered in FP32; all indices retained")
            slots = position[indices]
            if (slots < 0).any() or logits.shape != (len(indices), cache.meta["tasks"]):
                raise ValueError("Prediction batch IDs or task dimensions do not align")
            np.add.at(seen, slots, 1)
            pred[slots] = logits.float().sigmoid().cpu().numpy()
    if not np.all(seen == 1):
        raise ValueError("Prediction batching omitted or repeated molecules")
    return pred


def save_predictions(path, indices, y, p, dataset, seed, config_hash):
    temp = Path(str(path) + ".tmp")
    with open(temp, "wb") as handle:
        np.savez_compressed(handle, dataset_index=np.asarray(indices, dtype=np.int64),
                            y_true=np.asarray(y, dtype=np.float32), y_pred=np.asarray(p, dtype=np.float32),
                            labeled_mask=np.isfinite(y), dataset=dataset, seed=int(seed),
                            config_sha256=config_hash, schema=SCHEMA)
    os.replace(temp, path)


def neural_train(job, seconds):
    require_restore("neural_train")
    budget = Budget(seconds)
    dataset, config, seed = job["dataset"], job["config"], int(job["seed"])
    policy = schedule_policy(config)
    log = get_logger()
    assert_training_open(job["results_root"], dataset)
    path = run_directory(job["results_root"], dataset, config, seed)
    if (path / "run.json").is_file():
        validate_run_artifacts(path)
    if (path / "status.json").exists() and json_read(path / "status.json")["status"] == "complete":
        print(f"Already complete: {dataset} {config['model']} seed={seed}", flush=True)
        return
    path.mkdir(parents=True, exist_ok=True)
    cache = Cache(job["cache_root"], dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not job.get("allow_cpu", False):
        raise RuntimeError("Enable a Kaggle GPU accelerator. CPU is reserved for explicit smoke tests.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    seed_everything(seed)
    model = make_model(config, cache.meta["tasks"]).to(device)
    pos = np.asarray(cache.meta["train_positive"])
    observed = np.asarray(cache.meta["train_observed"])
    prior = np.log((pos + 1) / (observed - pos + 1))
    with torch.no_grad():
        if config.get("initialize_prior", True) and getattr(model, "task_readout", None) is not None:
            model.task_readout.bias.copy_(torch.as_tensor(prior, device=device))
        last = model.head[-1]
        if config.get("initialize_prior", True) and isinstance(last, torch.nn.Linear):
            last.bias.copy_(torch.as_tensor(prior, device=device))
    pos_weight = (torch.as_tensor(np.sqrt((observed - pos) / np.maximum(pos, 1)),
                                  dtype=torch.float32, device=device)
                  if config["pos_weight"] == "sqrt" else None)
    if pos_weight is not None and "config_revision" not in config:
        pos_weight = pos_weight.clamp(1, 10)  # Preserve the original V4 weighting during explicit migration.
    optimizer_type = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config.get("optimizer", "AdamW")]
    optimizer = optimizer_type(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=policy["cosine_t_max"],
                                                          eta_min=policy["eta_min"])
    if policy["warmup_epochs"]:
        from .schedules import learning_rate_factor
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: learning_rate_factor(step, config))
    amp = device.type == "cuda" and config["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    epoch, next_batch, stale, total_steps = 0, 0, 0, 0
    best, total_seconds, running_loss, running_labeled = -1.0, 0.0, 0.0, 0
    history = []
    numerics = numeric_state()
    longest_batch_seconds, checkpoint_seconds = 0.0, 0.0
    epoch_compute_seconds = 0.0
    epoch_started = None
    migration = None
    migrations = []
    env = environment()
    state = load_latest_checkpoint(path, device)
    if state is not None:
        if state["config"] != config or state["cache_sha256"] != cache.meta["cache_sha256"]:
            raise ValueError("Resume config/data mismatch; existing checkpoint was not overwritten")
        migrations = list(state.get("migrations", []))
        old_env = state["environment"]
        if old_env["packages"] != env["packages"]:
            raise RuntimeError("Dependency versions changed. Restore the original package versions to resume.")
        if not resume_source_matches(old_env, env):
            if not (job.get("allow_v4_migration", False) and old_env["source_sha256"] == LEGACY_V4_SOURCE
                    and "config_revision" not in config):
                raise RuntimeError("Source changed. Known V4 runs require CONFIG_PROFILE='restored' and "
                                   "ALLOW_V4_MIGRATION=True; new architecture configs start separate runs.")
            migration = {"from_source": old_env["source_sha256"], "to_source": env["source_sha256"],
                         "change": "Preserved old architecture/config/optimizer; applied numerical safety and protected cosine policy"}
            migrations.append(migration)
            log.warning("EXPLICIT V4 MIGRATION: %s", migration)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if migration is None:
            scheduler.load_state_dict(state["scheduler"])
            if state.get("schedule_policy", policy) != policy:
                raise ValueError("Resume schedule policy changed")
        scaler.load_state_dict(state["scaler"])
        epoch, next_batch = state["epoch"], state["next_batch"]
        stale, best, total_steps = state["stale"], state["best"], state["total_steps"]
        total_seconds, history = state["total_seconds"], state["history"]
        running_loss, running_labeled = state["running_loss"], state["running_labeled"]
        numerics.update(state.get("numerics", {}))
        epoch_compute_seconds = state.get("epoch_compute_seconds", 0.0)
        longest_batch_seconds = state.get("longest_batch_seconds", 0.0)
        checkpoint_seconds = state.get("checkpoint_seconds", 0.0)
        if migration is not None:
            scheduler.last_epoch = min(epoch, policy["cosine_t_max"])
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = policy["eta_min"] + (base_lr - policy["eta_min"]) * (
                    1 + math.cos(math.pi * scheduler.last_epoch / policy["cosine_t_max"])) / 2
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
        restore_rng(state["rng"])
        log.info("Resuming epoch=%s next_batch=%s skipped_batches=%s", epoch, next_batch, numerics["skipped_batches"])
    started = time.monotonic()
    config_hash = digest(config)
    manifest = {"schema": SCHEMA, "dataset": dataset, "model": config["model"], "seed": seed,
                "config_sha256": config_hash, "config": config, "cache_sha256": cache.meta["cache_sha256"],
                "environment": env, "schedule_policy": policy, "migrations": migrations, "parameters": sum(p.numel() for p in model.parameters()),
                "external_data": False, "test_used_for_training_or_selection": False,
                "determinism": "Seeded; GPU scatter reductions may not be bitwise deterministic",
                "large_graph_branch": {"gt96": cache.meta["large_graphs_gt96"],
                                       "gt128": cache.meta["large_graphs_gt128"]}}
    json_write(path / "run.json", manifest)

    def checkpoint(status):
        nonlocal checkpoint_seconds
        checkpoint_started = time.monotonic()
        elapsed = total_seconds + time.monotonic() - started
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "next_batch": next_batch, "stale": stale, "best": best,
                 "total_steps": total_steps, "total_seconds": elapsed, "history": history,
                 "running_loss": running_loss, "running_labeled": running_labeled, "rng": rng_state(),
                 "config": config, "environment": env, "cache_sha256": cache.meta["cache_sha256"],
                 "status": status, "schedule_policy": policy, "numerics": numerics, "migrations": migrations,
                 "longest_batch_seconds": longest_batch_seconds, "checkpoint_seconds": checkpoint_seconds,
                 "epoch_compute_seconds": epoch_compute_seconds}
        generation = save_latest_checkpoint(state, path)
        json_write(path / "history.json", history)
        json_write(path / "status.json", {"status": status, "epochs_completed": epoch, "next_batch": next_batch,
                                         "best_valid": best if best >= 0 else None, "training_seconds": elapsed,
                                         "total_steps": total_steps, "numerics": numerics,
                                         "skipped_batches": numerics["skipped_batches"],
                                         "checkpoint_generation": generation, "schedule_policy": policy,
                                         "precision": "fp16_amp" if amp else "fp32",
                                         "skipped_fraction": numerics["skipped_batches"] / max(1, total_steps + numerics["skipped_batches"]),
                                         "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None})
        checkpoint_seconds = max(checkpoint_seconds, time.monotonic() - checkpoint_started)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        while not should_stop(epoch, stale, policy):
            budget.check(60)
            batches = batches_for(cache, cache.splits["train"], config, seed, epoch)
            epoch_started = time.monotonic()
            model.train()
            for j in range(next_batch, len(batches)):
                # Cooperative checks leave measured checkpoint and batch headroom.
                budget.check(max(90.0, 2 * checkpoint_seconds + 2 * longest_batch_seconds))
                batch_started = time.monotonic()
                indices = batches[j]
                y = torch.as_tensor(np.array(cache.labels[indices]), dtype=torch.float32, device=device)
                if torch.isfinite(y).any():
                    inp = input_batch(cache, indices, config, device)
                    outcome = safe_training_step(model, optimizer, scaler, inp, y, config, device,
                                                 numerics, epoch=epoch, batch_index=j, indices=indices,
                                                 pos_weight=pos_weight)
                    if outcome["updated"]:
                        running_loss += outcome["loss"] * outcome["labeled"]
                        running_labeled += outcome["labeled"]
                        total_steps += 1
                longest_batch_seconds = max(longest_batch_seconds, time.monotonic() - batch_started)
                next_batch = j + 1
                if next_batch % 100 == 0 or (torch.isfinite(y).any() and not outcome["updated"]):
                    checkpoint("running")
            budget.check(max(90.0, 2 * checkpoint_seconds))
            if not running_labeled:
                raise FloatingPointError("Entire epoch had no successful labeled updates; refusing an empty training epoch")
            valid_idx = cache.splits["valid"]
            p = predict(model, cache, valid_idx, config, device, budget,
                        reserve_seconds=max(90.0, 2 * checkpoint_seconds + 2 * longest_batch_seconds))
            metrics = evaluate(dataset, np.asarray(cache.labels[valid_idx]), p)
            score = metrics["primary"]
            epoch_compute_seconds += time.monotonic() - epoch_started
            epoch_started = None
            history.append({"epoch": epoch + 1, "loss": running_loss / max(running_labeled, 1),
                            "valid_primary": score, "valid_ap": metrics["ap"], "valid_rocauc": metrics["rocauc"],
                            "epoch_seconds": epoch_compute_seconds, "optimizer_steps": total_steps,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                            "lr": optimizer.param_groups[0]["lr"], "skipped_batches": numerics["skipped_batches"],
                            "training_seconds": total_seconds + time.monotonic() - started})
            if score > best:
                best, stale = score, 0
                atomic_torch_save({"model": model.state_dict(), "config": config, "seed": seed,
                                   "best_epoch": epoch + 1, "cache_sha256": cache.meta["cache_sha256"]},
                                  path / "best.pt")
                save_predictions(path / "valid_predictions.npz", valid_idx, cache.labels[valid_idx],
                                 p, dataset, seed, config_hash)
                json_write(path / "valid_metrics.json", metrics)
            else:
                stale += 1
            log.info(f"{dataset} {config['model']} seed={seed} epoch={epoch + 1} "
                  f"validation {metrics['primary_metric']}={score:.6f} "
                     f"loss={history[-1]['loss']:.6f} lr={optimizer.param_groups[0]['lr']:.3g} "
                     f"stale={stale} skipped={numerics['skipped_batches']} "
                     f"steps={total_steps} skip_fraction={numerics['skipped_batches']/max(1,total_steps+numerics['skipped_batches']):.6%} "
                     f"epoch_seconds={epoch_compute_seconds:.1f} precision={'fp16_amp' if amp else 'fp32'}")
            epoch_compute_seconds = 0.0
            epoch += 1
            next_batch, running_loss, running_labeled = 0, 0.0, 0
            if scheduler.last_epoch < policy["cosine_t_max"]:
                scheduler.step()
            checkpoint("running")
        if best < 0:
            raise RuntimeError("Training ended without one complete validation evaluation")
        checkpoint("complete")
        log.info("Run complete: epochs=%s; schedule=%s; skipped_batches=%s", epoch, policy, numerics["skipped_batches"])
    except BudgetExpired:
        if epoch_started is not None:
            epoch_compute_seconds += time.monotonic() - epoch_started
        checkpoint("paused")
        log.info("Checkpoint saved cleanly; resume %s %s seed=%s epoch=%s batch=%s", dataset, config["model"], seed, epoch, next_batch)
        return "paused"
    except BaseException:
        checkpoint("failed")
        raise
    finally:
        persistence_checklist(Path(job["results_root"]).parent)
    return "complete"


def neural_test(run_path, cache_root, seconds):
    path = Path(run_path)
    run = json_read(path / "run.json")
    if json_read(path / "status.json")["status"] != "complete":
        raise ValueError("Incomplete runs cannot be reported as final results")
    cache = Cache(cache_root, run["dataset"])
    state = trusted_load(path / "best.pt")
    if state["cache_sha256"] != cache.meta["cache_sha256"]:
        raise ValueError("Wrong dataset cache for test evaluation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(run["config"], cache.meta["tasks"]).to(device)
    model.load_state_dict(state["model"])
    idx = cache.splits["test"]
    pred = predict(model, cache, idx, run["config"], device, Budget(seconds))
    save_predictions(path / "test_predictions.npz", idx, cache.labels[idx], pred, run["dataset"],
                     run["seed"], run["config_sha256"])
    metrics = evaluate(run["dataset"], np.asarray(cache.labels[idx]), pred)
    json_write(path / "test_metrics.json", metrics)
    return metrics
