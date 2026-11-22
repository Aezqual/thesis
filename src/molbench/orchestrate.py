"""Kaggle-safe session orchestration. A session cap is not a convergence guarantee."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
import shutil
from pathlib import Path

from .common import DATASETS, SEEDS, SCHEMA, digest, json_read, json_write
from .session_restore import require_restore, persistence_checklist
from .logging_utils import get_logger


def worker(payload, seconds):
    env = os.environ.copy()
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = str(payload.get("seed", 28))
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    payload = dict(payload, seconds=max(1, seconds - 60))
    try:
        completed = subprocess.run([sys.executable, "-m", "molbench.cli"],
                                    input=json.dumps(payload), text=True, env=env,
                                    timeout=max(1, seconds), check=False)
    except subprocess.TimeoutExpired:
        print("Watchdog stopped this worker. Its last atomic checkpoint is resumable.", flush=True)
        return "timeout"
    if completed.returncode == 75:
        return "paused"
    if completed.returncode:
        raise RuntimeError("Worker failed. Inspect the traceback; no result was fabricated.")
    return "ok"


def ensure_data(datasets, cache_root, download_root, deadline):
    require_restore("ensure_data cache check")
    for dataset in datasets:
        if dataset not in DATASETS:
            raise ValueError(dataset)
        remaining = deadline - time.monotonic()
        if remaining < 180:
            print("No time for another preparation stage. Save the outputs and resume.")
            return False
        status = worker({"action": "prepare", "dataset": dataset, "cache_root": str(cache_root),
                         "download_root": str(download_root)}, remaining - 30)
        if status != "ok" or not (Path(cache_root) / dataset / "manifest.json").exists():
            return False
    return True


def validate_resume_jobs(jobs, results_root, check_selection_scope=True):
    """Check planned scientific identities before writing plans or preparing data.

    Paths and worker scheduling options are not part of a scientific job identity.
    A saved plan proves that a pending job is intentional even when no run.json
    exists yet. A present run manifest must still match its exact requested job.
    """
    root = Path(results_root)

    def identity(job):
        return (job["dataset"], job["config"]["model"], digest(job["config"]), int(job["seed"]))

    requested = {}
    for job in jobs:
        requested.setdefault((job["dataset"], job["config"]["model"]), []).append(job)
    planned = set()
    for path in sorted((root / "_plans").glob("*.json")):
        plan = json_read(path)
        if not isinstance(plan, list):
            raise ValueError(f"Invalid saved experiment plan: {path}")
        try:
            planned.update(identity(job) for job in plan)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid saved experiment plan: {path}") from error

    for (dataset, model), pair_jobs in requested.items():
        hashes = {digest(job["config"]) for job in pair_jobs}
        scope_path = root / "_selection_scope" / dataset / f"{model}.json"
        if check_selection_scope and scope_path.is_file():
            scope = json_read(scope_path)
            if hashes != set(scope.get("config_sha256", [])):
                raise RuntimeError(f"Resume configuration mismatch for {dataset}/{model}: "
                                   "requested configurations differ from the saved selection scope. "
                                   "Keep the original settings/TRIALS, or declare a new fresh experiment.")
        pair_plan = {key for key in planned if key[:2] == (dataset, model)}
        existing_configs = set()
        for path in (root / dataset / model).glob("*/seed_*/run.json"):
            run = json_read(path)
            actual = digest(run["config"])
            if (run.get("config_sha256") != actual or run.get("dataset") != dataset
                    or run.get("model") != model or run["config"].get("model") != model
                    or path.parent.parent.name != actual[:16]
                    or path.parent.name != f"seed_{run.get('seed')}"):
                raise RuntimeError(f"Inconsistent restored run manifest: {path}")
            existing_configs.add(actual)
        for job in pair_jobs:
            key = identity(job)
            run_dir = root / dataset / model / key[2][:16] / f"seed_{key[3]}"
            manifest = run_dir / "run.json"
            if manifest.is_file():
                saved = json_read(manifest)
                if identity(saved) != key or saved["config"] != job["config"]:
                    raise RuntimeError(f"Resume configuration mismatch in {manifest}")
            elif run_dir.is_dir() and any(run_dir.iterdir()):
                raise RuntimeError(f"Partial run directory has no run.json: {run_dir}. "
                                   "Restore the complete saved outputs; this is not an unstarted job.")
            if pair_plan:
                if key not in pair_plan:
                    raise RuntimeError(f"Resume configuration mismatch for {dataset}/{model}: "
                                       f"seed {key[3]} and this configuration are absent from the saved plan.")
            elif key[2] not in existing_configs:
                raise RuntimeError(f"No saved plan or matching configuration for {dataset}/{model}. "
                                   "Attach the complete previous outputs; new experiments require fresh mode.")
            if not manifest.is_file():
                evidence = "saved experiment plan" if key in pair_plan else "matching saved configuration"
                print(f"Planned job not started: {dataset} {model} seed={key[3]} "
                      f"config={key[2][:16]}; verified against {evidence}.", flush=True)


def training_jobs(models, datasets, seeds, cache_root, results_root, trials=2, allow_cpu=False, config_profile="dataset_specific_v7",
                  run_mode="fresh", allow_v4_migration=False):
    from .ml import ML_MODELS, candidate_configs as ml_configs
    from .models import candidate_configs as neural_configs
    if tuple(seeds) != SEEDS:
        raise ValueError(f"This screening suite uses exactly {SEEDS}; create a separate official ten-run experiment later.")
    if trials not in (1, 2):
        raise ValueError("Use 1 fixed configuration or the 2 predeclared candidates")
    jobs = []
    for model in models:
        for dataset in datasets:
            if config_profile == "restored":
                existing = [json_read(p) for p in (Path(results_root) / dataset / model).glob("*/seed_*/run.json")]
                unique = {run["config_sha256"]: run["config"] for run in existing}
                if not unique:
                    raise RuntimeError(f"No restored configuration for {dataset}/{model}. Restrict DATASETS to "
                                       "the saved runs, or start RUN_MODE='fresh' with CONFIG_PROFILE='leader_backbone'.")
                configs = [unique[key] for key in sorted(unique)]
            elif config_profile in ("dataset_specific_v7", "leader_backbone"):
                configs = (ml_configs if model in ML_MODELS else neural_configs)(model, dataset)[:trials]
            else:
                raise ValueError("CONFIG_PROFILE must be dataset_specific_v7 or restored")
            for cfg in configs:
                for seed in seeds:
                    jobs.append({"action": "train", "dataset": dataset, "config": cfg, "seed": seed,
                                 "cache_root": str(cache_root), "results_root": str(results_root),
                                 "allow_cpu": allow_cpu, "allow_v4_migration": allow_v4_migration})
    if run_mode == "resume":
        validate_resume_jobs(jobs, results_root, check_selection_scope=config_profile != "restored")
    json_write(Path(results_root) / "_plans" / f"{digest(jobs)[:16]}.json", jobs)
    for model in models:
        for dataset in datasets:
            selected = sorted({digest(j["config"]) for j in jobs
                               if j["dataset"] == dataset and j["config"]["model"] == model})
            json_write(Path(results_root) / "_selection_scope" / dataset / f"{model}.json",
                       {"config_sha256": selected, "profile": config_profile,
                        "updated_at_ns": time.time_ns()})
            print(f"Declared selection scope: {dataset}/{model}, profile={config_profile}, configs={selected}", flush=True)
    return jobs


def execute_queue(jobs, deadline, job_minutes=None, round_robin=False):
    from .train import run_directory
    log = get_logger()
    if not jobs:
        log.info("No jobs scheduled.")
        return
    if round_robin and (job_minutes is None or job_minutes <= 0):
        raise ValueError("Round-robin requires a positive JOB_SLICE_MINUTES")
    if not round_robin and job_minutes is not None:
        raise ValueError("Set ROUND_ROBIN=True to use a slice; otherwise JOB_SLICE_MINUTES=None")
    queue_root = Path(jobs[0]["results_root"]) / "_queues"
    queue_root.mkdir(parents=True, exist_ok=True)
    queue_path = queue_root / f"{digest(jobs)[:16]}.json"
    old_queue = json_read(queue_path) if queue_path.exists() else {}
    cursor = int(old_queue.get("next", 0)) % len(jobs)

    def state_of(job):
        path = run_directory(job["results_root"], job["dataset"], job["config"], job["seed"])
        return json_read(path / "status.json") if (path / "status.json").exists() else {"status": "pending"}

    # Old round-robin queues pointed past the interrupted worker. Find a genuine
    # unfinished run instead of trusting that cursor when migrating old queues.
    if not round_robin and "active" not in old_queue:
        cursor = next((i for i, job in enumerate(jobs) if state_of(job).get("status") in
                       ("paused", "running", "failed")), cursor)
    visited_without_work = 0
    while deadline - time.monotonic() > 180:
        job = jobs[cursor]
        prior = state_of(job)
        if prior["status"] == "complete":
            cursor = (cursor + 1) % len(jobs)
            visited_without_work += 1
            if visited_without_work >= len(jobs):
                log.info("All requested configurations/seeds are complete.")
                return
            continue
        visited_without_work = 0
        seconds = deadline - time.monotonic() - 30
        if round_robin:
            seconds = min(job_minutes * 60, seconds)
        if seconds < 150:
            break
        json_write(queue_path, {"next": cursor, "active": cursor, "jobs": len(jobs),
                                "round_robin": round_robin, "updated_at_ns": time.time_ns(),
                                "active_job": job})
        log.info("Running %s %s seed=%s for up to %.1f minutes; prior state=%s",
                 job["dataset"], job["config"]["model"], job["seed"], seconds / 60, prior["status"])
        result = worker(job, seconds)
        after = state_of(job)
        if after["status"] == "complete" or round_robin:
            cursor = (cursor + 1) % len(jobs)
        json_write(queue_path, {"next": cursor, "active": cursor, "jobs": len(jobs),
                                "round_robin": round_robin, "updated_at_ns": time.time_ns(),
                                "last_worker_result": result, "last_run_state": after})
        if after["status"] != "complete" and not round_robin:
            break  # Keep this exact job first in the next chained session.
    log.info("Session work paused. Save full output directories and attach them to the next run.")


def preflight_jobs(jobs, deadline):
    """Check each pending neural configuration in its own worker before training."""
    seen = set()
    for job in jobs:
        if job["config"]["model"].startswith("ml_"):
            continue
        config_hash = digest(job["config"])
        key = (job["dataset"], config_hash)
        status = Path(job["results_root"]) / job["dataset"] / job["config"]["model"] / config_hash[:16] / f"seed_{job['seed']}" / "status.json"
        if key in seen or (status.is_file() and json_read(status).get("status") == "complete"):
            continue
        if deadline - time.monotonic() < 180:
            print("Session paused before hardware checks; preserve outputs and resume.", flush=True)
            return False
        seen.add(key)
        print(f"Before training: checking actual {job['dataset']} {job['config']['model']} "
              f"hidden={job['config']['hidden']} layers={job['config']['layers']} on packed data batches.", flush=True)
        if worker(dict(job, action="preflight"), deadline - time.monotonic() - 30) != "ok":
            return False
    return True


def run_training(models, datasets, cache_root, download_root, results_root,
                 notebook_started, session_hours=8.0, job_minutes=None, trials=2, allow_cpu=False,
                 round_robin=False, config_profile="dataset_specific_v7", run_mode="fresh", allow_v4_migration=False, include_reference=False, audit_pipeline=True):
    require_restore("run_training")
    deadline = notebook_started + session_hours * 3600 - 300
    os.environ["MOLBENCH_WORK_ROOT"] = str(Path(results_root).parent)
    if include_reference:
        if datasets != ["ogbg-molpcba"]:
            raise ValueError("The reference control belongs to the PCBA-only notebook")
        from .reference import prepare_reference
        prepare_reference()
        models = ["ref_gin_virtual", *models]
    try:
        # Validate resume/config compatibility before any expensive preparation.
        jobs = training_jobs(models, datasets, SEEDS, cache_root, results_root, trials, allow_cpu,
                             config_profile, run_mode, allow_v4_migration)
        if ensure_data(datasets, cache_root, download_root, deadline):
            if audit_pipeline:
                for dataset in datasets:
                    remaining = deadline - time.monotonic() - 60
                    if remaining < 180 or worker({"action": "audit", "dataset": dataset,
                            "cache_root": str(cache_root), "download_root": str(download_root)}, remaining) != "ok":
                        return
            if preflight_jobs(jobs, deadline):
                execute_queue(jobs, deadline, job_minutes, round_robin)
    finally:
        persistence_checklist(Path(results_root).parent)


def export_bundle(results_root, destination, include_checkpoints=False):
    """Only this experiment's artifacts; caches stay in Kaggle outputs separately."""
    root, destination = Path(results_root), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        print("No training outputs yet.")
        return None
    temp = destination.with_name(destination.name + ".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("molbench_results/EXPORT_MANIFEST.json", json.dumps({
            "resumable": bool(include_checkpoints),
            "purpose": "full results" if include_checkpoints else "analysis only; preserve full Kaggle outputs to resume"}))
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix == ".tmp" or path.name == "EXPORT_MANIFEST.json":
                continue
            if path.suffix not in {".json", ".npz", ".csv"} and not include_checkpoints:
                continue
            archive.write(path, "molbench_results/" + str(path.relative_to(root)))
    os.replace(temp, destination)
    print(f"Result ZIP: {destination}. Full checkpoints remain under {root}.", flush=True)
    return str(destination)


def display_export(results_root, models=None):
    """An executed .ipynb carries compact metrics/history; NPZ/weights stay external."""
    from IPython.display import JSON, display
    from .results import summaries
    rows = summaries(results_root, include_partial=True)
    if models is not None:
        rows = [row for row in rows if row["model"] in models]
    payload = {"schema": SCHEMA, "molbench_result_bundle": True, "rows": rows,
               "note": "Full prediction arrays and checkpoints are separate Kaggle output artifacts."}
    display(JSON(payload, expanded=False))
    return payload


def restore_results(sources, destination):
    """Package compatibility entry point; notebooks restore before source creation."""
    from .session_restore import restore_outputs, verify_restore
    work_root = Path(destination).parent
    if Path(destination).name != "molbench_results":
        raise ValueError("Restore into WORK_ROOT/molbench_results")
    report = restore_outputs(work_root, input_root=work_root / "no_auto_inputs", sources=sources,
                             mode="resume" if sources else "fresh")
    return verify_restore(report, work_root)
