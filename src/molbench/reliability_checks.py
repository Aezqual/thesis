"""Actual safety-path tests; synthetic fixtures are never benchmark results."""
from __future__ import annotations

import contextlib
import ast
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock

from .policy import schedule_policy, should_stop, session_budget
from .session_restore import (atomic_json, restore_outputs, verify_restore, require_restore,
                              read_json, committed_status)


def resume_queue_checks():
    """Exercise the real queue builder with synthetic configs/status, never weights."""
    from . import orchestrate
    from .common import digest, json_read, json_write
    neural = types.ModuleType("molbench.models")
    classical = types.ModuleType("molbench.ml")
    classical.ML_MODELS = ("ml_logistic", "ml_random_forest", "ml_xgboost")

    def candidates(model, dataset):
        return [{"model": model, "hidden": width, "fixture": True} for width in (300, 256)]

    neural.candidate_configs = classical.candidate_configs = candidates
    # The unchanged pure path helper avoids importing PyTorch for a queue-only test.
    tree = ast.parse(Path(__file__).with_name("train.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_directory")
    trainer = types.ModuleType("molbench.train")
    trainer.__dict__.update(Path=Path, digest=digest)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "actual run_directory", "exec"), trainer.__dict__)
    checks = []
    with tempfile.TemporaryDirectory(prefix="molbench_resume_queue_check_") as temporary, \
         mock.patch.dict(sys.modules, {"molbench.models": neural, "molbench.ml": classical,
                                       "molbench.train": trainer}), \
         contextlib.redirect_stdout(io.StringIO()):
        base = Path(temporary)
        first = base / "first/molbench_results"

        def build(root, mode="resume", models=("g01_bondgate_jk",), trials=2):
            return orchestrate.training_jobs(list(models), ["ogbg-molhiv", "ogbg-molpcba"],
                    [28, 87, 11], base / "cache", root, trials=trials, run_mode=mode)

        def make_run(root, job, status, epoch):
            path = trainer.run_directory(root, job["dataset"], job["config"], job["seed"])
            json_write(path / "run.json", {"dataset": job["dataset"], "model": job["config"]["model"],
                       "config": job["config"], "config_sha256": digest(job["config"]), "seed": job["seed"]})
            json_write(path / "status.json", {"status": status, "epochs_completed": epoch, "next_batch": 2})
            # Restore verifies file presence; this fixture is never unpickled.
            (path / "latest.pt").write_bytes(b"SYNTHETIC QUEUE FIXTURE - NOT MODEL WEIGHTS")
            if epoch and job["config"]["model"].startswith(("g", "nn_")):
                (path / "best.pt").write_bytes(b"SYNTHETIC BEST FIXTURE - NOT MODEL WEIGHTS")
                (path / "valid_predictions.npz").write_bytes(b"SYNTHETIC PREDICTION FIXTURE")
                json_write(path / "valid_metrics.json", {"synthetic_only": True})
            return path

        jobs = build(first, mode="fresh")
        assert len(jobs) == 12 and [j["seed"] for j in jobs[:3]] == [28, 87, 11]
        complete = make_run(first, jobs[0], "complete", 150)
        make_run(first, jobs[1], "paused", 8)
        original_completed_status = (complete / "status.json").read_bytes()
        json_write(first / "_queues" / f"{digest(jobs)[:16]}.json",
                   {"next": 1, "active": 1, "jobs": len(jobs), "round_robin": False})

        # Actual folder restore into a new work root, followed by actual plan validation.
        report = {"runs": [], "queues": [], "plans": []}
        second = base / "second/molbench_results"
        from .session_restore import restore_runs
        restore_runs([first], second, report)
        restored = build(second)
        assert len(restored) == 12
        assert not (second / "ogbg-molpcba").exists(), "Queue building must not train or prepare PCBA"
        assert all(a["config"] == b["config"] and a["seed"] == b["seed"] for a, b in zip(jobs, restored))
        assert restored == build(second), "Resume must preserve the job/queue fingerprint"
        checks.append("HIV completed/paused runs plus unstarted PCBA accepted after folder restore")

        # Preserve an unrelated older configuration without mixing it into the active scope.
        old_job = dict(restored[0], config=dict(restored[0]["config"], hidden=192))
        make_run(second, old_job, "paused", 3)
        assert len(build(second)) == 12
        checks.append("unrelated older configurations preserved")

        def rejected(call, message):
            before = {str(p.relative_to(second)): p.read_bytes() for p in second.rglob("*.json")}
            try:
                call()
            except (RuntimeError, ValueError) as error:
                assert message in str(error), str(error)
            else:
                raise AssertionError("Invalid resume was accepted")
            after = {str(p.relative_to(second)): p.read_bytes() for p in second.rglob("*.json")}
            assert before == after, "A rejected resume rewrote saved plans/status"

        def changed(model, dataset):
            rows = candidates(model, dataset)
            rows[1] = dict(rows[1], hidden=512)
            return rows

        with mock.patch.object(neural, "candidate_configs", side_effect=changed):
            rejected(lambda: build(second), "configuration mismatch")
        rejected(lambda: build(second, trials=1), "configuration mismatch")
        checks.append("changed single candidate and changed TRIALS rejected without writes")
        scope = second / "_selection_scope/ogbg-molhiv/g01_bondgate_jk.json"
        scope_data = scope.read_bytes()
        scope.unlink()
        with mock.patch.object(neural, "candidate_configs", side_effect=changed):
            rejected(lambda: build(second), "saved plan")
        scope.write_bytes(scope_data)
        rejected(lambda: build(second, models=("g02_moment_router",)), "No saved plan")
        checks.append("saved plan protects pending configurations even without selection-scope metadata")

        # A missing run manifest beside existing progress is not a never-started job.
        missing = trainer.run_directory(second, restored[-1]["dataset"], restored[-1]["config"], restored[-1]["seed"])
        json_write(missing / "status.json", {"status": "paused", "epochs_completed": 2})
        rejected(lambda: build(second), "no run.json")
        (missing / "status.json").unlink()
        missing.rmdir()
        checks.append("partial run with missing manifest rejected")

        # A plan also legitimately exists when preparation used the whole first session.
        prep_root = base / "preprocessing/molbench_results"
        build(prep_root, mode="fresh")
        assert len(build(prep_root)) == 12
        # All three classical models can have pending model/dataset pairs, too.
        ml_root = base / "classical/molbench_results"
        ml_jobs = build(ml_root, mode="fresh", models=classical.ML_MODELS)
        make_run(ml_root, ml_jobs[0], "paused", 1)
        assert len(build(ml_root, models=classical.ML_MODELS)) == 36
        checks.append("preparation-only plans and pending classical model/dataset pairs accepted")

        # Reuse the actual old queue cursor: completed seed 28 must not run again.
        queue_path = second / "_queues" / f"{digest(restored)[:16]}.json"
        json_write(queue_path, {"next": 1, "active": 1, "jobs": len(restored), "round_robin": False})
        calls = []

        def pause_worker(job, seconds):
            path = trainer.run_directory(second, job["dataset"], job["config"], job["seed"])
            prior = json_read(path / "status.json")
            calls.append((job["dataset"], job["seed"], prior["epochs_completed"]))
            json_write(path / "status.json", dict(prior, status="paused", epochs_completed=9))
            return "paused"

        with mock.patch.object(orchestrate.time, "monotonic", return_value=0), \
             mock.patch.object(orchestrate, "worker", side_effect=pause_worker):
            orchestrate.execute_queue(restored, 1000)
        assert calls == [("ogbg-molhiv", 87, 8)], calls
        assert json_read(queue_path)["next"] == 1

        def complete_worker(job, seconds):
            calls.append((job["dataset"], job["seed"], "complete fixture"))
            make_run(second, job, "complete", 150 if job["dataset"] == "ogbg-molhiv" else 50)
            return "ok"

        with mock.patch.object(orchestrate.time, "monotonic", return_value=0), \
             mock.patch.object(orchestrate, "worker", side_effect=complete_worker):
            orchestrate.execute_queue(build(second), 1000)
        assert len(calls) == 12 and calls[1][:2] == ("ogbg-molhiv", 87)
        assert sum(dataset == "ogbg-molpcba" for dataset, _, _ in calls) == 6
        final_complete = trainer.run_directory(second, restored[0]["dataset"], restored[0]["config"], 28)
        assert (final_complete / "status.json").read_bytes() == original_completed_status
        checks.append("paused seed retained, completed seed skipped, all pending PCBA jobs eventually visited")
    return {"passed": checks, "method": "actual restore/queue functions, synthetic metadata and mocked workers; no GPU training"}


def resume_source_checks():
    from .common import source_digest, resume_source_matches
    actual = source_digest()
    assert resume_source_matches({"source_sha256": actual}, {"source_sha256": actual})
    assert not resume_source_matches({"source_sha256": "legacy_or_modified"}, {"source_sha256": actual})
    assert not resume_source_matches({}, {"source_sha256": actual})
    return "passed: V7 same-source resumes accepted; legacy/modified/unidentified sources rejected"


def restore_checks():
    saved_env = {key: os.environ.get(key) for key in ("MOLBENCH_RESTORE_REPORT", "MOLBENCH_REQUIRE_RESTORE")}
    try:
        with tempfile.TemporaryDirectory(prefix="molbench_restore_check_") as temporary:
            base = Path(temporary)
            inputs, work = base / "inputs", base / "work"
            run = Path("ogbg-molhiv/g01_bondgate_jk/synthetic_config/seed_28")
            for source, epoch in (("a-newer", 12), ("z-older", 3)):
                root = inputs / source / "molbench_results"
                path = root / run
                atomic_json(path / "run.json", {"config_sha256": "synthetic", "config": {"synthetic": True}})
                atomic_json(path / "status.json", {"status": "paused", "epochs_completed": epoch, "next_batch": 2})
                (path / "latest.pt").write_bytes(f"synthetic-only-epoch-{epoch}".encode())
                atomic_json(root / "_queues/q.json", {"next": 0, "jobs": 1, "updated_at_ns": epoch})
                atomic_json(root.parent / "molbench_cache/ogbg-molhiv/fp_progress.json", {"next_row": epoch})
                (root.parent / "molbench_cache/ogbg-molhiv/fp.npy").write_bytes(b"synthetic-cache-fixture")
                (root.parent / "molbench_downloads/ogbg-molhiv").mkdir(parents=True)
                (root.parent / "molbench_downloads/ogbg-molhiv/official.zip.part").write_bytes(b"fixture")
            os.environ["MOLBENCH_REQUIRE_RESTORE"] = "1"
            os.environ.pop("MOLBENCH_RESTORE_REPORT", None)
            try:
                require_restore("synthetic premature cache check")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Cache access was allowed before restore")
            with contextlib.redirect_stdout(io.StringIO()):
                report = restore_outputs(work, inputs, mode="resume")
                try:
                    require_restore("before verification")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Unverified restore was accepted")
                verify_restore(report, work)
            require_restore("after verification")
            assert committed_status(work / "molbench_results" / run)["epochs_completed"] == 12
            assert report["runs"][0]["source"].find("a-newer") >= 0
            assert (work / "molbench_downloads/ogbg-molhiv/official.zip.part").is_file()
            assert read_json(work / "molbench_cache/ogbg-molhiv/fp_progress.json")["next_row"] == 12
            # A missing attachment fails even if a local queue remains.
            for mode in ("resume", "fresh"):
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        restore_outputs(work, base / "missing", mode=mode)
                    except RuntimeError as error:
                        assert "BROKEN RESUME CHAIN" in str(error)
                    else:
                        raise AssertionError("A queue with missing attachments silently started fresh")
            # Equal progress with different weights is not decided by glob order.
            older = inputs / "z-older/molbench_results" / run
            atomic_json(older / "status.json", {"status": "paused", "epochs_completed": 12, "next_batch": 2})
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    restore_outputs(base / "conflict", inputs, mode="resume")
                except RuntimeError as error:
                    assert "Conflicting equal-progress" in str(error)
                else:
                    raise AssertionError("Conflicting tied checkpoints were silently merged")
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return "passed: progress precedence, coherent directory copy, missing-chain failure, conflict rejection and order guard"


def policy_checks(configs):
    assert session_budget(9.0, 1.0) == 8.0
    for config in configs:
        policy = schedule_policy(config, warn=False)
        for epoch in range(policy["min_epochs"]):
            assert not should_stop(epoch, 100000, policy)
        assert should_stop(policy["max_epochs"], 0, policy)
    for bad in ({"max_epochs": 150, "cosine_t_max": 150, "min_epochs": 150, "patience": 20},
                {"max_epochs": 150, "cosine_t_max": 149, "min_epochs": 40, "patience": 20}):
        try:
            schedule_policy(bad, warn=False)
        except ValueError:
            pass
        else:
            raise AssertionError("Inconsistent schedule was accepted")
    return "passed: stopping cannot preempt cosine completion; invalid policies rejected"


def numeric_and_checkpoint_checks():
    import torch
    from .numerics import numeric_state, safe_training_step, NumericalLimitExceeded
    from .train import save_latest_checkpoint, load_latest_checkpoint
    from .models import SafeBatchNorm1d
    torch.manual_seed(28)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class FailThenRecover(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = SafeBatchNorm1d(2)
            self.out = torch.nn.Linear(2, 1)
            self.fail_calls = 2 if device.type == "cuda" else 1

        def forward(self, x):
            value = self.out(self.bn(x))
            if self.fail_calls:
                self.fail_calls -= 1
                return value * float("nan")
            return value

    model = FailThenRecover().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {"amp": True, "fp32_retry": True, "grad_clip": 1.0,
              "rank_weight": 0.0, "max_nonfinite_batches": 100}
    x = torch.tensor([[1., 2.], [3., 1.], [2., 4.], [0., 1.]], device=device)
    y = torch.tensor([[1.], [0.], [1.], [0.]], device=device)
    original = {k: v.detach().clone() for k, v in model.state_dict().items()}
    counters = numeric_state()
    outcome = safe_training_step(model, optimizer, scaler, x, y, config, device, counters, indices=range(4))
    assert not outcome["updated"] and counters["skipped_batches"] == 1
    assert all(torch.equal(model.state_dict()[k], v) for k, v in original.items()), "Skipped batch changed weights or BatchNorm state"
    for _ in range(3):
        outcome = safe_training_step(model, optimizer, scaler, x, y, config, device, counters, indices=range(4))
        if outcome["updated"]:
            break
    assert outcome["updated"] and all(torch.isfinite(v).all() for v in model.state_dict().values())
    assert any(not torch.equal(model.state_dict()[k], v) for k, v in original.items()), "Finite batch did not update model"
    with tempfile.TemporaryDirectory(prefix="molbench_checkpoint_check_") as temporary:
        path = Path(temporary)
        policy = schedule_policy({"max_epochs": 3, "patience": 2}, warn=False)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=policy["cosine_t_max"])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "numerics": counters, "epoch": 1, "next_batch": 2, "total_steps": 1, "status": "paused"}
        save_latest_checkpoint(state, path)
        loaded = load_latest_checkpoint(path, device)
        duplicate = FailThenRecover().to(device)
        duplicate.load_state_dict(loaded["model"])
        assert all(torch.equal(v, duplicate.state_dict()[k]) for k, v in model.state_dict().items())
        assert loaded["numerics"] == counters
        second_optimizer = torch.optim.Adam(duplicate.parameters(), lr=0.001)
        second_optimizer.load_state_dict(loaded["optimizer"])
        assert second_optimizer.state_dict()["param_groups"] == optimizer.state_dict()["param_groups"]
        # Simulate interruption after writing the next slot but BEFORE committing its pointer.
        with mock.patch("molbench.train.json_write", side_effect=OSError("synthetic interrupted commit")):
            try:
                save_latest_checkpoint(dict(state, epoch=2), path)
            except OSError:
                pass
        assert load_latest_checkpoint(path)["epoch"] == 1
        # Exercise the actual scheduler: every completed schedule ends at eta_min.
        lrs = []
        for _ in range(3):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if scheduler.last_epoch < policy["cosine_t_max"]:
                scheduler.step()
        assert lrs[-1] == scheduler.eta_min
    model.fail_calls = 2 if device.type == "cuda" else 1
    try:
        safe_training_step(model, optimizer, scaler, x, y, dict(config, max_nonfinite_batches=0), device, numeric_state())
    except NumericalLimitExceeded:
        pass
    else:
        raise AssertionError("Numerical skip limit did not fail loudly")
    return {"device": str(device), "nan_skip_then_recovery": "passed", "skip_limit": "passed",
            "weights_and_batchnorm_unchanged_on_skip": "passed", "checkpoint_identical_weights": "passed",
            "counter_resume": "passed", "interrupted_atomic_commit": "passed", "cosine_minimum_reached": "passed"}


def run_checks(work_root, run_mode, models=None, config_profile="dataset_specific_v7"):
    from .models import candidate_configs, GNN_MODELS, NN_MODELS
    from .acceptance import trajectory_checks
    root = Path(work_root)
    report = read_json(root / "molbench_session/restore_report.json")
    if not report or "restore_verified" not in report["events"]:
        raise AssertionError("Restore verification did not run")
    events = report["events"]
    assert events.index("restore_completed") < events.index("restore_verified") < events.index("source_creation_started")
    if run_mode == "resume":
        assert report["attached_results_roots"], "No prior results found: resume chain broken"
        prior = f"confirmed {len(report['runs'])} restored runs; see restore verification output"
    else:
        prior = (f"confirmed {len(report['runs'])} restored runs" if report["runs"] else
                 "not applicable: explicitly selected fresh/analysis mode; no prior training claimed")
    configs = []
    selected = [m for m in (GNN_MODELS if models is None else models) if m in (*GNN_MODELS, *NN_MODELS)]
    for name in selected:
        for dataset in ("ogbg-molhiv", "ogbg-molpcba"):
            configs.extend(candidate_configs(name, dataset))
    if config_profile == "restored":
        configs += [read_json(p)["config"] for p in (root / "molbench_results").glob("ogbg-*/*/*/seed_*/run.json")
                    if read_json(p)["model"] in selected]
    return {"synthetic_only": True, "actual_prior_results": prior,
            "restore_before_source_and_cache": "passed (receipt and runtime guard)",
            "restore_fixtures": restore_checks(), "schedules": policy_checks(configs),
            "resume_queue": resume_queue_checks(), "resume_source": resume_source_checks(),
            "torch_checks": numeric_and_checkpoint_checks(),
            "neural_trajectory": trajectory_checks() if selected else "not required for this notebook's non-neural model list"}
