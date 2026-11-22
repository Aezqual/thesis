"""Standard-library-only restoration; also executed BEFORE notebook source writes.

Only attach your own saved output directories. No checkpoint pickle is loaded here.
Each run is copied as a unit. Progress ties with different weights are an error.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile


RESTORE_VERSION = 7


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def copy_directory(source, target):
    """Stage a COMPLETE directory, then replace; never merge checkpoint files."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_name(target.name + ".restore_tmp")
    backup = target.with_name(target.name + ".restore_backup")
    if backup.exists() and not target.exists():
        os.replace(backup, target)
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(source, stage, ignore=shutil.ignore_patterns("*.tmp", "*.restore_tmp", "*.restore_backup"))
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        os.replace(target, backup)
    os.replace(stage, target)
    if backup.exists():
        shutil.rmtree(backup)


def committed_status(folder):
    status = dict(read_json(folder / "status.json", {}) or {})
    pointer = read_json(folder / "latest.json")
    if pointer:
        weight = folder / pointer["file"]
        if weight.parent != folder or not weight.is_file():
            raise RuntimeError(f"Missing committed checkpoint: {weight}")
        # The pointer is committed after the weight file. A killed status write
        # cannot make an older status override a newer checkpoint position.
        status.update(epochs_completed=pointer["epoch"], next_batch=pointer["next_batch"],
                      total_steps=pointer["total_steps"], checkpoint_generation=pointer["generation"])
        if status.get("checkpoint_generation") != (read_json(folder / "status.json", {}) or {}).get("checkpoint_generation"):
            status["status"] = pointer.get("status", "paused")
    return status


def run_rank(folder):
    state = committed_status(folder)
    return (int(state.get("epochs_completed", 0)), int(state.get("next_batch", 0)),
            int(state.get("tasks_completed", 0)), int((read_json(folder / "progress.json", {}) or {}).get("unit", 0)), int(state.get("total_steps", 0)),
            int(state.get("checkpoint_generation", 0)), int(state.get("status") == "complete"))


def artifact_digest(path):
    """Hash artifact contents, ignoring ZIP container timestamps in NPZ files."""
    path = Path(path)
    if path.suffix == ".npz":
        value = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                payload = archive.read(name)
                value.update(name.encode("utf-8"))
                value.update(len(payload).to_bytes(8, "big"))
                value.update(payload)
        return value.hexdigest()
    if path.suffix == ".json":
        try:
            normalized = json.dumps(read_json(path), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, json.JSONDecodeError):
            normalized = path.read_bytes()
        return hashlib.sha256(normalized).hexdigest()
    return sha256(path)


def run_signature(folder, include_test=True):
    run = read_json(Path(folder) / "run.json", {}) or {}
    # Ensembles are derived result artifacts, not resumable model training.
    # They are recreated from the frozen member predictions by finalize(); a
    # repeated save can differ by harmless floating-point or NPZ-container
    # details, so never let an ensemble duplicate block member restoration.
    if str(run.get("model", "")).startswith("ensemble_"):
        return {}
    pointer = read_json(folder / "latest.json")
    names = [pointer["file"]] if pointer else ["latest.pt"]
    names += ["best.pt", "valid_metrics.json", "valid_predictions.npz"]
    if include_test:
        names += ["test_metrics.json", "test_predictions.npz"]
    names += [str(p.relative_to(folder)) for p in sorted(folder.rglob("*.joblib"))]
    return {name: artifact_digest(folder / name) for name in names if (folder / name).is_file()}


def validate_run_artifacts(folder):
    """Reject disclosed progress whose required model artifacts are missing."""
    folder = Path(folder)
    run = read_json(folder / "run.json", {}) or {}
    state = committed_status(folder)
    model = run.get("model", run.get("config", {}).get("model", ""))
    if model.startswith("ml_"):
        progress = read_json(folder / "progress.json", {}) or {}
        task = int(progress.get("task", state.get("tasks_completed", 0)))
        required = [folder / "tasks" / f"task_{i:03d}.joblib" for i in range(task)]
        if int(progress.get("unit", 0)):
            required += [folder / "tasks" / f"task_{task:03d}_{kind}.joblib" for kind in ("latest", "best")]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise RuntimeError(f"Classical progress has missing resume weights: {missing}. Attach the complete outputs.")
    else:
        progressed = any(int(state.get(k, 0)) > 0 for k in ("epochs_completed", "next_batch", "total_steps"))
        if progressed and not (folder / "latest.json").is_file() and not (folder / "latest.pt").is_file():
            raise RuntimeError(f"Run has training progress but no resume weights: {folder}. Attach full outputs.")
        if model.startswith(("g", "nn_", "ref_")) and int(state.get("epochs_completed", 0)) > 0:
            required = ("best.pt", "valid_predictions.npz", "valid_metrics.json")
            missing = [name for name in required if not (folder / name).is_file()]
            if missing:
                raise RuntimeError(f"Committed validation epoch has missing best-checkpoint artifacts at {folder}: {missing}")
    return state


def discover_roots(input_root, sources):
    roots = {name: set() for name in ("molbench_results", "molbench_cache", "molbench_downloads")}
    base = Path(input_root)
    if not sources and base.is_dir():
        for name in roots:
            for path in base.rglob(name):
                if path.is_dir():
                    roots[name].add(path.resolve())
    for given in sources:
        given = Path(given)
        if not given.is_dir():
            raise FileNotFoundError(f"Restore source is missing: {given}")
        if given.name in roots:
            roots[given.name].add(given.resolve())
            parent = given.parent
        else:
            parent = given
        for name in roots:
            if (parent / name).is_dir():
                roots[name].add((parent / name).resolve())
    usable = set()
    for root in roots["molbench_results"]:
        export = read_json(root / "EXPORT_MANIFEST.json", {}) or {}
        if export.get("resumable") is False:
            print(f"Ignoring compact analysis export (no resume weights): {root}", flush=True)
        else:
            usable.add(root)
    roots["molbench_results"] = usable
    return {name: sorted(paths, key=str) for name, paths in roots.items()}


def restore_runs(roots, destination, report):
    candidates = {}
    for root in [*roots, destination]:
        for folder in root.glob("ogbg-*/*/*/seed_*"):
            if folder.is_dir() and not (folder / "run.json").is_file():
                # Empty pre-initialization directories contain no progress to lose.
                if any(p.is_file() and not p.name.endswith(".tmp") for p in folder.rglob("*")):
                    raise RuntimeError(f"Saved run artifacts have no run.json: {folder}. Restore the complete output folder.")
        for run in root.glob("ogbg-*/*/*/seed_*/run.json"):
            key = str(run.parent.relative_to(root))
            candidates.setdefault(key, []).append(run.parent)
    for relative, folders in sorted(candidates.items()):
        folders = list(dict.fromkeys(folders))
        manifests = [read_json(p / "run.json") for p in folders]
        if len({r["config_sha256"] for r in manifests}) != 1:
            raise RuntimeError(f"Configuration collision at {relative}; choose the correct source explicitly.")
        ordered = sorted(folders, key=run_rank, reverse=True)
        winner = ordered[0]
        tied = [p for p in ordered if run_rank(p) == run_rank(winner)]
        if len(tied) > 1:
            # Test inference adds artifacts without advancing training epochs or
            # checkpoint generations. First prove identical training/validation
            # artifacts, then retain the coherent copy with completed inference.
            signature = run_signature(winner, include_test=False)
            for other in tied[1:]:
                if run_signature(other, include_test=False) != signature:
                    raise RuntimeError(f"Conflicting equal-progress runs: {winner} and {other}. "
                                       "Detach the unwanted version; glob order cannot decide this.")
            completed_test = [p for p in tied if all((p / name).is_file()
                              for name in ("test_metrics.json", "test_predictions.npz"))]
            if completed_test:
                winner = completed_test[0]
                completed_signature = run_signature(winner)
                for other in completed_test[1:]:
                    if run_signature(other) != completed_signature:
                        raise RuntimeError(f"Conflicting completed test outputs: {winner} and {other}")
                print(f"Identical training progress: preserving completed test outputs from {winner}", flush=True)
            else:
                # Partial test exports cannot be treated as completed inference.
                # Preserve one whole directory; finalize will recompute the pair.
                winner = max(tied, key=lambda p: sum((p / name).is_file()
                             for name in ("test_metrics.json", "test_predictions.npz")))
            ordered = [winner, *(p for p in ordered if p != winner)]
        pointer = read_json(winner / "latest.json")
        if pointer and sha256(winner / pointer["file"]) != pointer["sha256"]:
            raise RuntimeError(f"Committed checkpoint checksum failed: {winner}")
        status = validate_run_artifacts(winner)
        target = destination / relative
        copy_directory(winner, target)
        report["runs"].append({"run": relative, "source": str(winner), "destination": str(target),
                               "status": status, "candidates": [str(p) for p in ordered]})
        print(f"RESTORED RUN {relative}: source={winner}; rank={run_rank(winner)}; "
              f"status={status.get('status', 'unknown')}; epochs_completed={status.get('epochs_completed', 0)}", flush=True)
        for loser in ordered[1:]:
            print(f"  not selected: {loser}; rank={run_rank(loser)}", flush=True)
    # Plans/locks must agree. Queue order is merely a hint; execution rechecks every
    # run and prioritizes unfinished work. New queues include a wall-clock revision.
    for kind in ("_plans", "_queues"):
        groups = {}
        for root in [*roots, destination]:
            for file in (root / kind).glob("*.json"):
                groups.setdefault(file.name, []).append(file)
        for name, files in sorted(groups.items()):
            files = list(dict.fromkeys(files))
            values = [read_json(p) for p in files]
            if kind == "_plans" and any(v != values[0] for v in values[1:]):
                raise RuntimeError(f"Conflicting experiment plans: {name}")
            if kind == "_queues":
                winner = max(files, key=lambda p: (read_json(p).get("updated_at_ns", 0), p.stat().st_mtime_ns))
            else:
                winner = files[0]
            atomic_json(destination / kind / name, read_json(winner))
            report["queues" if kind == "_queues" else "plans"].append(
                {"path": str(destination / kind / name), "source": str(winner), "state": read_json(winner)})
            print(f"RESTORED {kind}/{name}: {winner}", flush=True)
    scopes = {}
    for root in [*roots, destination]:
        for scope in root.glob("_selection_scope/ogbg-*/*.json"):
            scopes.setdefault(str(scope.relative_to(root)), []).append(scope)
    for relative, files in scopes.items():
        latest = max(files, key=lambda p: read_json(p)["updated_at_ns"])
        tied = [p for p in files if read_json(p)["updated_at_ns"] == read_json(latest)["updated_at_ns"]]
        if any(read_json(p) != read_json(latest) for p in tied):
            raise RuntimeError(f"Conflicting selection scopes: {relative}")
        atomic_json(destination / relative, read_json(latest))
        print(f"RESTORED selection scope {relative}: {latest}", flush=True)
    locks = {}
    for root in [*roots, destination]:
        for lock in root.glob("ogbg-*/experiment_lock.json"):
            locks.setdefault(str(lock.relative_to(root)), []).append(lock)
    for relative, files in locks.items():
        if len({sha256(p) for p in files}) != 1:
            raise RuntimeError(f"Conflicting test-release locks: {relative}")
        atomic_json(destination / relative, read_json(files[0]))


def cache_rank(folder):
    manifest = read_json(folder / "manifest.json")
    if manifest:
        required = ["nodes", "edges", "bonds", "labels", "fp", "paths", "node_ptr", "edge_ptr", "path_ptr",
                    "train_idx", "valid_idx", "test_idx"]
        missing = [name for name in required if not (folder / f"{name}.npy").is_file()]
        if missing:
            raise RuntimeError(f"Cache manifest exists but arrays are missing at {folder}: {missing}")
    fp = read_json(folder / "fp_progress.json", {}) or {}
    paths = read_json(folder / "path_progress.json", {}) or {}
    for progress, name in ((fp, "fp.npy"), (paths, "paths.npy")):
        if progress.get("next_row", 0) and not (folder / name).is_file():
            raise RuntimeError(f"Partial cache progress exists but {name} is missing at {folder}")
    return (int(manifest is not None), int(paths.get("next_row", 0)),
            int(fp.get("next_row", 0)), len(list(folder.glob("*.done.json"))))


def restore_data(roots, work_root, report):
    for name in ("molbench_cache", "molbench_downloads"):
        destination = work_root / name
        groups = {}
        for root in [*roots[name], destination]:
            for dataset in root.glob("ogbg-*"):
                if dataset.is_dir():
                    groups.setdefault(dataset.name, []).append(dataset)
        for dataset, folders in sorted(groups.items()):
            folders = list(dict.fromkeys(folders))
            if name == "molbench_cache":
                complete = [read_json(p / "manifest.json") for p in folders if (p / "manifest.json").is_file()]
                if len({m["cache_sha256"] for m in complete}) > 1:
                    raise RuntimeError(f"Conflicting prepared cache definitions for {dataset}")
                winner = max(folders, key=lambda p: (cache_rank(p), p.stat().st_mtime_ns))
            else:
                # The raw-location marker is written only after extraction. Prefer
                # a complete extraction, then a full archive, then a partial download.
                winner = max(folders, key=lambda p: (
                    int((p / "raw_location.json").is_file()),
                    sum(f.stat().st_size for f in p.glob("*.zip")),
                    sum(f.stat().st_size for f in p.glob("*.part")), p.stat().st_mtime_ns))
            target = destination / dataset
            copy_directory(winner, target)
            report["data"].append({"kind": name, "dataset": dataset, "source": str(winner), "destination": str(target)})
            print(f"RESTORED {name}/{dataset}: {winner} -> {target}", flush=True)


def restore_outputs(work_root, input_root="/kaggle/input", sources=(), mode="resume"):
    if mode not in ("fresh", "resume", "analysis"):
        raise ValueError("RUN_MODE must be fresh, resume or analysis")
    work_root = Path(work_root)
    report = {"version": RESTORE_VERSION, "mode": mode, "started_at_ns": time.time_ns(),
              "runs": [], "queues": [], "plans": [], "data": [], "events": ["restore_started"]}
    roots = discover_roots(input_root, sources)
    report["attached_results_roots"] = [str(p) for p in roots["molbench_results"]]
    print("Attached result roots:", report["attached_results_roots"], flush=True)
    # This is the first operation in the notebook allowed to inspect working data.
    prior_queues = list((work_root / "molbench_results" / "_queues").glob("*.json"))
    if not roots["molbench_results"] and (mode == "resume" or prior_queues):
        raise RuntimeError("BROKEN RESUME CHAIN: no attached molbench_results directory. "
                           "Attach the previous saved version's full outputs. For the first-ever run only, "
                           "set RUN_MODE='fresh'. A discarded interactive directory cannot be recovered.")
    if mode == "fresh":
        local = work_root / "molbench_results"
        if any(local.glob("ogbg-*/*/*/seed_*/run.json")):
            raise RuntimeError("Fresh mode found local trained runs. Use a clean container for a new experiment.")
        if roots["molbench_results"]:
            print("FRESH: attached training results are ignored; only data caches/downloads may be reused.", flush=True)
        (work_root / "molbench_results").mkdir(parents=True, exist_ok=True)
    elif mode == "resume":
        restore_runs(roots["molbench_results"], work_root / "molbench_results", report)
    else:
        print("ANALYSIS: inputs stay read-only; compact exports need no checkpoint weights.", flush=True)
    if mode == "resume" and not report["runs"] and not any(roots[n] for n in ("molbench_cache", "molbench_downloads")):
        raise RuntimeError("Resume attachments contain neither runs nor preprocessing progress.")
    if mode != "analysis":
        restore_data(roots, work_root, report)
    report["events"].append("restore_completed")
    report["completed_at_ns"] = time.time_ns()
    report_path = work_root / "molbench_session" / "restore_report.json"
    atomic_json(report_path, report)
    os.environ["MOLBENCH_RESTORE_REPORT"] = str(report_path)
    return report


def verify_restore(report, work_root):
    if report["events"][-1] != "restore_completed":
        raise RuntimeError("Restore was not completed before verification")
    print("RESTORE VERIFICATION", flush=True)
    for row in report["runs"]:
        status = committed_status(Path(row["destination"]))
        print(f"  {row['run']}: status={status.get('status', 'unknown')}, "
              f"epochs_completed={status.get('epochs_completed', 0)}, next_batch={status.get('next_batch', 0)}", flush=True)
    print("Queue state:", json.dumps(report["queues"], indent=2), flush=True)
    if not report["attached_results_roots"] and report["queues"]:
        raise RuntimeError("Queue indicates prior work but no prior results were attached")
    if report["mode"] == "resume" and not report["attached_results_roots"]:
        raise RuntimeError("Resume requires attached results")
    report["events"].append("restore_verified")
    atomic_json(Path(work_root) / "molbench_session" / "restore_report.json", report)
    print(f"Verified {len(report['runs'])} run directories. Source creation and cache checks are now permitted.", flush=True)
    return report


def require_restore(stage):
    """Guard worker/cache entry points when launched by a notebook."""
    receipt = os.environ.get("MOLBENCH_RESTORE_REPORT")
    if receipt:
        report = read_json(receipt)
        if not report or "restore_verified" not in report["events"]:
            raise RuntimeError(f"{stage} attempted before restore verification")
        return report
    if os.environ.get("MOLBENCH_REQUIRE_RESTORE") == "1":
        raise RuntimeError(f"{stage} attempted before restoration")
    return None  # Standalone package callers must manage their own paths explicitly.


def persistence_checklist(work_root):
    root = Path(work_root)
    print("PERSISTENCE CHECKLIST", flush=True)
    for name in ("molbench_results", "molbench_cache", "molbench_downloads"):
        path = root / name
        count = sum(1 for p in path.rglob("*") if p.is_file()) if path.exists() else 0
        print(f"  Save output directory {path}: {count} files", flush=True)
    print("  Verify the saved Kaggle VERSION contains these folders before starting another run.\n"
          "  Attach that version's output files to the SAME notebook, set RUN_MODE='resume', Run All.\n"
          "  Keep config/profile, seeds and dependency versions fixed when resuming.\n"
          "  The .ipynb and compact result ZIP do not contain all resume weights.\n"
          "  Save & Run All starts a new container; unsaved interactive files are not carried over.", flush=True)
