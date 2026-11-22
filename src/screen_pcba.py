#!/usr/bin/env python
"""Single-seed screening runner for ogbg-molpcba on top of the molbench V7.1 package plus review fixes.

Every run uses the package's own trainer: same cached graphs, features, official splits,
batching, loss and checkpointing as the archived 19returns config-A runs. The epoch budget
differs (max = min epochs, cosine ending at the last epoch, no early stop), and the custom
models switch on the 2026-10-15 review fixes (see src/molbench/REVIEW_FIXES.md):
virtual_per_depth, exact_params and, for g04, diffusion_bond_values; plus the second-review
settings REVIEW2_SETTINGS (pair_dropout 0.1 for g07/g09/g10, lr 3e-4 for g10, dropout 0.2 for g01/g03).

Layout
  src/molbench/                     V7.1 package + review fixes (fingerprint EXPECTED_SOURCE).
                                    Do not edit it during a screen: any edit blocks resuming runs.
                                    The untouched original is in outputs/archive/molbench_19_pcba_configA.
  data/molbench_cache/ogbg-molpcba  processed graphs and official splits (reused, never rebuilt)
  data/molbench_downloads/          OGB archive and the frozen official GIN/GCN reference source
  outputs/screen_pcba/              (default --work)
    plan.json                       jobs: model, seed, full frozen config; epoch budget; max_parallel
    molbench_results/ogbg-molpcba/<model>/<config16>/seed_<s>/   one folder per run
    screen_results.csv              one row per run; finished runs ranked by validation AP
    probe.json                      measured per-model timing and memory sample
    logs/                           controller.log and one log per run

Commands (normally through ./run_screen.sh)
  init        create plan.json            probe      time real batches per model
  run         controller (resumable)      worker     train one job, then test AP from best.pt
  add-seeds   extra seeds, same config    parallel   change max_parallel while running
  status      progress and ETA            csv        rebuild screen_results.csv
  state       complete / incomplete / unstarted (used by the run queue in run_screen.sh)
  init --recipe long200 applies RECIPES (later rounds, e.g. the 200-epoch round in outputs/pcba_200ep)

Additions outside the package (the package files stay byte-identical):
  * ref_gcn_virtual: the official OGB GCN+VN, built from the same frozen official gnn.py/conv.py
    snapshot as the package's GIN+VN control, with gnn_type="gcn" and identical defaults,
    batching and trainer. Installed by install_patches().
  * ref_gin_virtual and ref_gcn_virtual are both built by official_reference_model(): the
    package's own GIN+VN builder crashes under PyG 2.6.1 (KeyError: 'conv'); see that function.
  * The package's Kaggle "persistence checklist" printout is silenced.
  * Stop signals are cooperative: the first SIGINT/SIGTERM/SIGHUP makes the package's own budget
    check stop at the next batch boundary and save a clean "paused" checkpoint (a second signal
    interrupts immediately).
Test AP is computed once per run, after training, from best.pt (the best-validation epoch).
Selection and ranking use validation AP only.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
DATA = REPO / "data"
CACHE_ROOT = DATA / "molbench_cache"
DEFAULT_WORK = REPO / "outputs" / "screen_pcba"
DATASET = "ogbg-molpcba"
EXPECTED_SOURCE = "471bba9f911845e4a1f3d33cf1c2c30169be7ddb5b86bd1ef89eaf6d4706be67"  # V7.1 + review fixes 1 + 2
REVIEW1_SOURCE = "2769086d49cd9c3f13628ac45b4e789ab630ce182d55bcb10c3dd886629aef65"  # V7.1 + review fixes 1 only
ORIGINAL_SOURCE = "2b7cc474fbd0c33dfcc755cf0797086a62cea06b7142d4b1b419c3914c98c0a3"  # untouched V7.1 (notebook)
REVIEW_FIXES = {"virtual_per_depth": True, "exact_params": True}  # all custom GNNs
G04_FIXES = {"diffusion_bond_values": True}
# Second review (2026-10-15 evening), set before any run of the fixed models had a result:
# regularise the pair blocks, which had no dropout; give g10 (g09 + recycling) g09's learning rate;
# give g01 and g03, the only models without dropout, a moderate one. See src/molbench/REVIEW_FIXES.md.
REVIEW2_SETTINGS = {
    "g01_bondgate_jk": {"dropout": 0.2},
    "g03_atom_bond_dual": {"dropout": 0.2},
    "g07_bond_path_former": {"pair_dropout": 0.1},
    "g09_triad_refiner": {"pair_dropout": 0.1},
    "g10_recycle_triad": {"pair_dropout": 0.1, "lr": 3e-4},
}
# Later rounds: init --recipe NAME applies these on top of the screen settings.
RECIPES = {
    # 200-epoch round (2026-10-25). In the 100-epoch screen g09 was flat after epoch 80 and g10
    # dropped after epoch 90; the archived 200-epoch g09 runs overfit after epoch 95 (training
    # loss kept falling, validation AP flat). Longer training therefore gets more regularisation.
    "long200": {
        "g07_bond_path_former": {"pair_dropout": 0.2},
        "g09_triad_refiner": {"dropout": 0.2, "pair_dropout": 0.2},
        "g10_recycle_triad": {"dropout": 0.2, "pair_dropout": 0.2},
    },
}
STOP_REQUESTED = [False]
EXPECTED_CACHE = "eadcb2b350d4654c31bd31f4f77f31c75262acb8b3c0f47705bec87829159b43"
GIN_MODEL, GCN_MODEL = "ref_gin_virtual", "ref_gcn_virtual"
EXIT_NO_CUDA, EXIT_LOCKED, EXIT_NOT_COMPLETE = 3, 4, 5
BIG_SECONDS = 60 * 24 * 3600.0
CSV_FIELDS = ["rank", "model", "seed", "epochs", "epochs_completed", "best_epoch", "valid_ap", "test_ap",
              "valid_rocauc", "test_rocauc", "parameters", "epoch_seconds", "train_hours", "status",
              "config_sha16", "run_dir"]


# ----------------------------------------------------------------------------- small helpers
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


class FileLock:
    """flock-based lock; released automatically if the process dies (also on power loss)."""

    def __init__(self, path, blocking=True):
        self.path, self.blocking, self.handle = Path(path), blocking, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+")
        flags = fcntl.LOCK_EX | (0 if self.blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(self.handle, flags)
        except BlockingIOError:
            self.handle.close()
            self.handle = None
            raise
        return self

    def __exit__(self, *exc):
        if self.handle:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()


def driver_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def plan_path(work):
    return work / "plan.json"


def read_plan(work):
    plan = read_json(plan_path(work))
    if plan is None:
        sys.exit(f"No plan at {plan_path(work)}. Create one with: init")
    return plan


def job_key(job):
    return f"{job['model']}/{job['config_sha256'][:16]}/seed_{job['seed']}"


def run_dir(work, job):
    return work / "molbench_results" / DATASET / job["model"] / job["config_sha256"][:16] / f"seed_{job['seed']}"


def job_finished(work, job):
    folder = run_dir(work, job)
    status = read_json(folder / "status.json", {}) or {}
    return status.get("status") == "complete" and (folder / "test_metrics.json").is_file()


def typical_epoch_seconds(history):
    """Median epoch time, ignoring epochs cut short by a stop or power cut (their earlier part is not timed)."""
    seconds = [h["epoch_seconds"] for h in history if h.get("epoch_seconds")]
    if not seconds:
        return None
    full = [s for s in seconds if s >= 0.7 * max(seconds)]
    return statistics.median(full), len(full)


def mem_available_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("nan")


# ----------------------------------------------------------------------------- molbench setup
def setup_molbench():
    os.environ["MOLBENCH_WORK_ROOT"] = str(DATA)  # reference source: data/molbench_downloads/ogbg-molpcba/ogb_reference
    for var in ("MOLBENCH_RESTORE_REPORT", "MOLBENCH_REQUIRE_RESTORE"):
        os.environ.pop(var, None)  # standalone use: no notebook restore gate
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from molbench.common import source_digest
    if source_digest() != EXPECTED_SOURCE:
        sys.exit("src/molbench differs from the frozen V7.1 package (fingerprint mismatch). "
                 "Restore it; started runs can only resume with identical code.")
    install_patches()


def official_reference_model(config, tasks, gnn_type):
    """Same construction as molbench.reference.OfficialGINVirtual, with a selectable gnn_type.

    One deliberate difference: the official conv.py module stays registered as sys.modules["conv"].
    The package version removes it before building the layers, and PyG 2.6.1's MessagePassing
    inspector then fails with KeyError: 'conv' (the package's GIN+VN control cannot be built).
    """
    import importlib.util
    import torch
    from torch_geometric.data import Data
    from molbench import reference
    reference.prepare_reference(config["reference_source"])
    root = reference.source_root()
    existing = sys.modules.get("conv")
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() != (root / "conv.py").resolve():
        raise RuntimeError("Another module named 'conv' is loaded; refusing to replace it")
    spec = importlib.util.spec_from_file_location("conv", root / "conv.py")
    conv = importlib.util.module_from_spec(spec)
    sys.modules["conv"] = conv
    spec.loader.exec_module(conv)
    spec = importlib.util.spec_from_file_location("molbench_ogb_reference_gnn_" + gnn_type, root / "gnn.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.official = upstream.GNN(num_tasks=tasks, num_layer=config["layers"], emb_dim=config["hidden"],
                                         gnn_type=gnn_type, virtual_node=True, residual=False,
                                         drop_ratio=config["dropout"], JK="last", graph_pooling="mean")

        @property
        def head(self):
            return (self.official.graph_pred_linear,)

        def forward(self, batch):
            data = Data(x=batch["x"], edge_index=batch["edge"], edge_attr=batch["bond"], batch=batch["batch"])
            return self.official(data)

    return Wrapper()


def install_patches():
    from molbench import train
    if getattr(train, "_screen_patched", False):
        return
    original_make, original_batches = train.make_model, train.batches_for

    def make_model(config, tasks):
        if config["model"] == GIN_MODEL:
            return official_reference_model(config, tasks, "gin")
        if config["model"] == GCN_MODEL:
            return official_reference_model(config, tasks, "gcn")
        return original_make(config, tasks)

    def batches_for(cache, ids, config, seed, epoch):
        if config["model"] == GCN_MODEL:  # identical official-style batching to GIN+VN
            config = dict(config, model=GIN_MODEL)
        return original_batches(cache, ids, config, seed, epoch)

    class StopAwareBudget(train.Budget):
        """The package checks its budget at every batch boundary; a stop request ends it there."""
        def check(self, reserve=30):
            if STOP_REQUESTED[0]:
                from molbench.common import BudgetExpired
                raise BudgetExpired("Stop requested; saving a checkpoint at a batch boundary")
            return super().check(reserve)

    train.make_model = make_model
    train.batches_for = batches_for
    train.GNN_MODELS = (*train.GNN_MODELS, GCN_MODEL)
    train.persistence_checklist = lambda *args, **kwargs: None
    train.Budget = StopAwareBudget
    train._screen_patched = True


def default_models():
    from molbench.models import GNN_MODELS
    return [*GNN_MODELS, GIN_MODEL, GCN_MODEL]


def screening_config(model, epochs):
    from molbench.models import GNN_MODELS, candidate_configs
    from molbench.policy import schedule_policy
    if model in GNN_MODELS:
        config = candidate_configs(model, DATASET)[0]  # config A
        if not config["candidate"].startswith("A_"):
            raise RuntimeError(f"Unexpected first candidate for {model}: {config['candidate']}")
        config.update(REVIEW_FIXES)
        if model == "g04_diffusion_mix":
            config.update(G04_FIXES)
        config.update(REVIEW2_SETTINGS.get(model, {}))
    elif model == GIN_MODEL:
        config = candidate_configs(model, DATASET)[0]
    elif model == GCN_MODEL:
        from molbench.reference import reference_config
        config = reference_config(DATASET)
        config.update(model=GCN_MODEL, config_revision="official_gcn_control_v7",
                      candidate="official_GCN_VN_control")
    else:
        raise ValueError(f"Unknown model {model}")
    config.update(max_epochs=epochs, min_epochs=epochs, cosine_t_max=epochs - 1, patience=epochs)
    schedule_policy(config, warn=False)
    return config


# ----------------------------------------------------------------------------- init / add-seeds / parallel
def cmd_init(args):
    work = args.work
    if plan_path(work).exists():
        sys.exit(f"{plan_path(work)} already exists. Use add-seeds to extend it.")
    setup_molbench()
    from molbench.common import digest
    from molbench.data import Cache
    cache = Cache(CACHE_ROOT, DATASET)
    if cache.meta["cache_sha256"] != EXPECTED_CACHE:
        sys.exit("Unexpected molpcba cache fingerprint")
    from molbench.policy import schedule_policy
    recipe = RECIPES[args.recipe] if args.recipe else {}
    jobs = []
    first = set(args.first or [])
    for model in (args.models or default_models()):
        config = screening_config(model, args.epochs)
        if model in recipe:
            config.update(recipe[model])
            schedule_policy(config, warn=False)
        jobs.append({"model": model, "seed": args.seed, "round": -1 if model in first else 0,
                     "config_sha256": digest(config), "config": config})
    plan = {"schema": "screen-pcba-v1", "dataset": DATASET, "epochs": args.epochs, "max_parallel": 1,
            "parallel_slowdown": None, "created": now(), "package_source_sha256": EXPECTED_SOURCE,
            "cache_sha256": EXPECTED_CACHE, "recipe": args.recipe, "recipe_settings": recipe, "jobs": jobs}
    (work / "logs").mkdir(parents=True, exist_ok=True)
    atomic_write_json(plan_path(work), plan)
    print(f"Plan written: {len(jobs)} jobs, {args.epochs} epochs, seed {args.seed} -> {plan_path(work)}")
    for job in jobs:
        print(f"  {job_key(job)}")


def cmd_add_seeds(args):
    work = args.work
    with FileLock(work / ".plan.lock"):
        plan = read_plan(work)
        next_round = 1 + max(int(j.get("round", 0)) for j in plan["jobs"])
        added = []
        for model in args.models:
            base = [j for j in plan["jobs"] if j["model"] == model]
            if not base:
                sys.exit(f"{model} is not in the plan; nothing added")
            for seed in args.seeds:
                if any(j["model"] == model and int(j["seed"]) == seed for j in plan["jobs"]):
                    print(f"  already planned: {model} seed {seed}")
                    continue
                job = {"model": model, "seed": seed, "round": next_round,
                       "config_sha256": base[0]["config_sha256"], "config": base[0]["config"]}
                plan["jobs"].append(job)
                added.append(job_key(job))
        atomic_write_json(plan_path(work), plan)
    print("Added:" if added else "Nothing added.")
    for key in added:
        print(f"  {key}")


def cmd_parallel(args):
    with FileLock(args.work / ".plan.lock"):
        plan = read_plan(args.work)
        plan["max_parallel"] = args.n
        if args.slowdown is not None:
            plan["parallel_slowdown"] = args.slowdown
        atomic_write_json(plan_path(args.work), plan)
    print(f"max_parallel = {args.n}" + (f", parallel_slowdown = {args.slowdown}" if args.slowdown else ""))


# ----------------------------------------------------------------------------- worker
def cmd_worker(args):
    def on_stop_signal(signum, frame):
        if not STOP_REQUESTED[0]:
            STOP_REQUESTED[0] = True  # cooperative: the next budget check saves a clean checkpoint
            print(f"[{now()}] Signal {signum}: stopping at the next batch boundary", flush=True)
            return
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)  # second signal: interrupt now, let the checkpoint finish
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_stop_signal)

    work = args.work
    plan = read_plan(work)
    matches = [j for j in plan["jobs"] if j["model"] == args.model and int(j["seed"]) == args.seed]
    if len(matches) != 1:
        sys.exit(f"Job {args.model} seed {args.seed} not found exactly once in the plan")
    job = matches[0]
    key = job_key(job)
    setup_molbench()
    import torch
    if not torch.cuda.is_available():
        print(f"[{now()}] CUDA is not available; not training {key}", flush=True)
        return EXIT_NO_CUDA
    try:
        lock = FileLock(work / "locks" / (key.replace("/", "__") + ".lock"), blocking=False).__enter__()
    except BlockingIOError:
        print(f"[{now()}] Another process is already training {key}", flush=True)
        return EXIT_LOCKED

    from molbench.common import digest, json_read, json_write
    from molbench.data import Cache
    from molbench.train import neural_test, neural_train, run_directory
    if digest(job["config"]) != job["config_sha256"]:
        sys.exit("Plan config does not match its recorded hash")
    if Cache(CACHE_ROOT, DATASET).meta["cache_sha256"] != EXPECTED_CACHE:
        sys.exit("Unexpected molpcba cache fingerprint")
    folder = run_directory(work / "molbench_results", DATASET, job["config"], job["seed"])
    if folder != run_dir(work, job):
        sys.exit("Run directory layout mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    meta = read_json(folder / "screen.json", {}) or {}
    meta.update(driver="src/screen_pcba.py", driver_sha256=driver_sha256(), plan_round=job.get("round", 0),
                epochs_budget=job["config"]["max_epochs"], package_source_sha256=EXPECTED_SOURCE,
                gcn_patch=job["model"] == GCN_MODEL, test_from="best.pt (best validation epoch)")
    meta.setdefault("first_started", now())
    json_write(folder / "screen.json", meta)

    print(f"[{now()}] Training {key}: {job['config']['max_epochs']} epochs, "
          f"MemAvailable {mem_available_gb():.1f} GB", flush=True)
    neural_train({"dataset": DATASET, "config": job["config"], "seed": int(job["seed"]),
                  "results_root": str(work / "molbench_results"), "cache_root": str(CACHE_ROOT),
                  "allow_cpu": False}, BIG_SECONDS)
    status = json_read(folder / "status.json")["status"]
    if status != "complete":
        print(f"[{now()}] {key} stopped with status={status}; it resumes on the next start", flush=True)
        return EXIT_NOT_COMPLETE
    if not (folder / "test_metrics.json").is_file():
        from molbench.common import BudgetExpired
        best_epoch = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)["best_epoch"]
        print(f"[{now()}] Computing test AP from best.pt (epoch {best_epoch}) with ogb.Evaluator", flush=True)
        try:
            neural_test(folder, CACHE_ROOT, BIG_SECONDS)
        except BudgetExpired:
            print(f"[{now()}] Stopped before the test AP was saved; it is computed on the next start", flush=True)
            return EXIT_NOT_COMPLETE
    test = json_read(folder / "test_metrics.json")
    valid = json_read(folder / "valid_metrics.json")
    meta.update(test_computed=meta.get("test_computed") or now(), test_evaluator=test.get("evaluator"))
    json_write(folder / "screen.json", meta)
    print(f"[{now()}] DONE {key}: valid AP {valid['primary']:.6f}  test AP {test['primary']:.6f}", flush=True)
    lock.__exit__(None, None, None)
    return 0


# ----------------------------------------------------------------------------- results CSV
def run_row(work, job, failed):
    folder = run_dir(work, job)
    status = read_json(folder / "status.json")
    history = read_json(folder / "history.json", []) or []
    valid = read_json(folder / "valid_metrics.json")
    test = read_json(folder / "test_metrics.json")
    run = read_json(folder / "run.json", {}) or {}
    row = {"model": job["model"], "seed": job["seed"], "epochs": job["config"]["max_epochs"],
           "config_sha16": job["config_sha256"][:16], "run_dir": str(folder.relative_to(work)),
           "parameters": run.get("parameters", "")}
    if status is None:
        row.update(status="failed" if job_key(job) in failed else "pending", epochs_completed=0)
        return row
    row["epochs_completed"] = status.get("epochs_completed", 0)
    row["train_hours"] = f"{status.get('training_seconds', 0) / 3600:.2f}"
    if history:
        scores = [h["valid_primary"] for h in history]
        row["best_epoch"] = 1 + scores.index(max(scores))  # best.pt is saved on strict improvement
        typical = typical_epoch_seconds(history)
        if typical:
            row["epoch_seconds"] = f"{typical[0]:.1f}"
    if valid:
        row.update(valid_ap=f"{valid['primary']:.6f}", valid_rocauc=f"{valid['rocauc']:.6f}")
    if test:
        row.update(test_ap=f"{test['primary']:.6f}", test_rocauc=f"{test['rocauc']:.6f}")
    if job_key(job) in failed:
        row["status"] = "failed"
    elif status.get("status") == "complete":
        row["status"] = "done" if test else "awaiting test"
    else:
        row["status"] = "in progress"
    return row


def write_csv(work):
    plan = read_plan(work)
    failed = set(read_json(work / "failed.json", []) or [])
    rows = [run_row(work, job, failed) for job in plan["jobs"]]
    done = sorted((r for r in rows if r["status"] == "done"), key=lambda r: -float(r["valid_ap"]))
    for rank, row in enumerate(done, 1):
        row["rank"] = rank
    order = {"in progress": 0, "awaiting test": 1, "pending": 2, "failed": 3}
    rest = sorted((r for r in rows if r["status"] != "done"),
                  key=lambda r: (order.get(r["status"], 9), r["model"], int(r["seed"])))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(done + rest)
    with FileLock(work / ".csv.lock"):
        atomic_write_text(work / "screen_results.csv", buffer.getvalue())
    return done + rest


def cmd_csv(args):
    rows = write_csv(args.work)
    print(f"Wrote {args.work / 'screen_results.csv'} ({len(rows)} rows)")


# ----------------------------------------------------------------------------- controller
def ordered_jobs(plan, probe):
    estimate = {m: v.get("epoch_seconds_est", 0.0) for m, v in (probe or {}).get("models", {}).items()}
    position = {id(j): i for i, j in enumerate(plan["jobs"])}
    # Earlier rounds first; within a round the longest jobs first (shorter overall finish with 2 slots).
    return sorted(plan["jobs"], key=lambda j: (int(j.get("round", 0)), -estimate.get(j["model"], 0.0), position[id(j)]))


def gpu_need_gb(probe, model):
    """Planning estimate of a run's GPU memory: probe peak x1.5 margin + 0.5 GB CUDA context."""
    measured = (probe or {}).get("models", {}).get(model)
    return measured["peak_reserved_gb"] * 1.5 + 0.5 if measured else 6.0


def cmd_run(args):
    work = args.work
    (work / "logs").mkdir(parents=True, exist_ok=True)
    try:
        controller_lock = FileLock(work / ".controller.lock", blocking=False).__enter__()
    except BlockingIOError:
        print("A controller is already running for this work folder.")
        return 0
    logfile = open(work / "logs" / "controller.log", "a", encoding="utf-8")

    def log(message):
        line = f"[{now()}] {message}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    procs = {}  # key -> (Popen, job, log handle)
    attempts, retry_at = {}, {}
    failed = set(read_json(work / "failed.json", []) or [])
    state = {"stopping": False, "no_cuda": False}

    def on_signal(signum, frame):
        if not state["stopping"]:
            log(f"Signal {signum}: asking {len(procs)} worker(s) to checkpoint and exit")
        state["stopping"] = True
        for proc, _, _ in procs.values():
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)

    log(f"Controller started (pid {os.getpid()}), work={work}")
    write_csv(work)
    while True:
        for key, (proc, job, handle) in list(procs.items()):
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            del procs[key]
            if code == 0:
                log(f"Finished {key}")
            elif state["stopping"]:
                log(f"Stopped {key} (exit {code}); it resumes from its last checkpoint")
            elif code == EXIT_NO_CUDA:
                log("CUDA is unavailable (driver problem?). Not starting more runs; fix the GPU and start again.")
                state["no_cuda"] = True
            elif code == EXIT_LOCKED:
                log(f"{key} is being trained by another process; retrying in 10 min")
                retry_at[key] = time.time() + 600
            else:
                attempts[key] = attempts.get(key, 0) + 1
                if attempts[key] >= 3:
                    failed.add(key)
                    atomic_write_json(work / "failed.json", sorted(failed))
                    log(f"FAILED {key} (exit {code}) three times; skipping it. See its log in {work / 'logs'}")
                else:
                    retry_at[key] = time.time() + 120
                    log(f"{key} exited with {code}; retry {attempts[key]}/2 in 2 min")
            write_csv(work)
        if state["stopping"] or state["no_cuda"]:
            if not procs:
                break
            time.sleep(2)
            continue
        plan = read_plan(work)
        probe = read_json(work / "probe.json")
        limit = max(1, int(plan.get("max_parallel", 1)))
        todo = [j for j in ordered_jobs(plan, probe) if job_key(j) not in failed and not job_finished(work, j)]
        startable = [j for j in todo if job_key(j) not in procs and retry_at.get(job_key(j), 0) <= time.time()]
        while len(procs) < limit and startable:
            if procs:  # a second (or later) concurrent run: only if RAM and GPU memory allow it
                reason = None
                gpu_used = sum(gpu_need_gb(probe, j["model"]) for _, j, _ in procs.values())
                fitting = [j for j in startable
                           if gpu_used + gpu_need_gb(probe, j["model"]) <= float(plan.get("gpu_budget_gb", 14.0))]
                if time.time() - state.get("last_start", 0) < 180:
                    reason = "waiting 3 min after the last start for memory use to settle"
                elif mem_available_gb() < float(plan.get("min_free_ram_gb", 4.0)):
                    reason = f"MemAvailable {mem_available_gb():.1f} GB is below {plan.get('min_free_ram_gb', 4.0)} GB"
                elif not fitting:
                    reason = "no pending run fits in the remaining GPU memory"
                if reason:
                    if reason != state.get("blocked") and not reason.startswith("waiting"):
                        log(f"Not starting another run yet: {reason}")
                    state["blocked"] = reason
                    break
                state["blocked"] = None
                job = fitting[0]
                startable.remove(job)
            else:
                job = startable.pop(0)
            state["last_start"] = time.time()
            key = job_key(job)
            handle = open(work / "logs" / f"{job['model']}_seed{job['seed']}.log", "a", encoding="utf-8")
            handle.write(f"\n##### worker started {now()}\n")
            handle.flush()
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--work", str(work), "worker",
                   "--model", job["model"], "--seed", str(job["seed"])]
            procs[key] = (subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=REPO), job, handle)
            log(f"Started {key} (pid {procs[key][0].pid}); running {len(procs)}/{limit}; "
                f"MemAvailable {mem_available_gb():.1f} GB")
        if not procs and not todo:
            write_csv(work)
            log("All planned runs are finished" + (f"; {len(failed)} failed" if failed else "") + ".")
            break
        time.sleep(5)
    write_csv(work)
    log("Controller exiting")
    controller_lock.__exit__(None, None, None)
    return 0


# ----------------------------------------------------------------------------- probe
def cmd_probe(args):
    """Time a spread of real training batches, a validation sample and one checkpoint per model."""
    work = args.work
    setup_molbench()
    import gc
    import numpy as np
    import torch
    from molbench.common import file_digest
    from molbench.data import Cache
    from molbench import train
    from molbench.numerics import numeric_state, safe_training_step
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available")
    device = torch.device("cuda")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    plan = read_plan(work)
    cache = Cache(CACHE_ROOT, DATASET)
    tasks = cache.meta["tasks"]
    valid = cache.splits["valid"]
    sample = np.sort(np.random.default_rng(0).choice(valid, size=min(4096, len(valid)), replace=False))
    probe_dir = work / "_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    seen, results = set(), (read_json(work / "probe.json", {}) or {}).get("models", {})
    for job in plan["jobs"]:
        model_name, config = job["model"], job["config"]
        if model_name in seen or (args.models and model_name not in args.models):
            continue
        seen.add(model_name)
        train.seed_everything(int(job["seed"]))
        model = train.make_model(config, tasks).to(device)
        opt_type = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config.get("optimizer", "AdamW")]
        optimizer = opt_type(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        counters = numeric_state()
        batches = train.batches_for(cache, cache.splits["train"], config, int(job["seed"]), 0)
        n = len(batches)
        picks = sorted(set(np.linspace(10, n - 1, args.batches).astype(int).tolist()))

        def step(indices):
            y = torch.as_tensor(np.array(cache.labels[indices]), dtype=torch.float32, device=device)
            if torch.isfinite(y).any():
                inp = train.input_batch(cache, indices, config, device)
                safe_training_step(model, optimizer, scaler, inp, y, config, device, counters,
                                   epoch=0, batch_index=0, indices=indices, pos_weight=None)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for indices in batches[:10]:
            step(indices)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for i in picks:
            step(batches[i])
        torch.cuda.synchronize()
        per_batch = (time.perf_counter() - started) / len(picks)
        started = time.perf_counter()
        train.predict(model, cache, sample, config, device)
        torch.cuda.synchronize()
        valid_seconds = (time.perf_counter() - started) * len(valid) / len(sample)
        started = time.perf_counter()
        train.atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, probe_dir / "ckpt.pt")
        file_digest(probe_dir / "ckpt.pt")
        checkpoint_seconds = time.perf_counter() - started
        epoch_est = n * per_batch + (n // 100 + 1) * checkpoint_seconds + valid_seconds
        epochs = int(config["max_epochs"])
        results[model_name] = {
            "batches_per_epoch": n, "sec_per_batch": per_batch, "timed_batches": len(picks),
            "valid_seconds": valid_seconds, "checkpoint_seconds": checkpoint_seconds,
            "epoch_seconds_est": epoch_est, "run_hours_est": (epochs * epoch_est + valid_seconds) / 3600,
            "parameters": sum(p.numel() for p in model.parameters()),
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "skipped_batches": counters["skipped_batches"], "measured": now()}
        r = results[model_name]
        print(f"{model_name:22s} {n:6d} batches x {per_batch * 1000:6.1f} ms + valid {valid_seconds:5.0f} s "
              f"+ ckpt {checkpoint_seconds:4.2f} s -> {epoch_est / 60:5.1f} min/epoch, {r['run_hours_est']:5.1f} h/run, "
              f"GPU peak {r['peak_reserved_gb']:.2f} GB, params {r['parameters']:,}", flush=True)
        atomic_write_json(work / "probe.json", {"measured": now(), "gpu": torch.cuda.get_device_name(0),
                                                "models": results})
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    (probe_dir / "ckpt.pt").unlink(missing_ok=True)
    total = sum(r["run_hours_est"] for r in results.values())
    print(f"Sum over models (one at a time): {total:.1f} h = {total / 24:.1f} days")


# ----------------------------------------------------------------------------- status / ETA
def simulate_wall_hours(remaining_hours, slots, slowdown):
    """List scheduling: with k>1 jobs sharing the GPU, each progresses at 1/slowdown of its solo speed."""
    queue, active, clock = list(remaining_hours), [], 0.0
    while queue or active:
        while queue and len(active) < slots:
            active.append(queue.pop(0))
        rate = 1.0 if len(active) == 1 else 1.0 / slowdown
        step = min(active) / rate
        clock += step
        active = [a - step * rate for a in active if a - step * rate > 1e-9]
    return clock


def cmd_status(args):
    work = args.work
    plan = read_plan(work)
    probe = read_json(work / "probe.json", {}) or {}
    rows = {(r["model"], int(r["seed"])): r for r in write_csv(work)}
    print(f"{'model':22s} {'seed':>4s} {'status':13s} {'epoch':>9s} {'best ep':>7s} {'valid AP':>9s} {'test AP':>9s} {'min/ep':>6s}")
    # Measured epoch times (runs with at least 2 full epochs) replace probe estimates, and their
    # ratio to the probe calibrates the estimates of runs that have not started yet.
    measured, ratios = {}, []
    for job in plan["jobs"]:
        typical = typical_epoch_seconds(read_json(run_dir(work, job) / "history.json", []) or [])
        if typical and typical[1] >= 2:
            measured[job_key(job)] = typical[0]
            est = probe.get("models", {}).get(job["model"], {}).get("epoch_seconds_est")
            if est:
                ratios.append(typical[0] / est)
    calibration = statistics.median(ratios) if ratios else float(plan.get("eta_calibration", 1.27))
    remaining = []
    for job in ordered_jobs(plan, probe):
        r = rows[(job["model"], int(job["seed"]))]
        progress = f"{r.get('epochs_completed', 0)}/{r['epochs']}"
        minutes = f"{float(r['epoch_seconds']) / 60:.1f}" if r.get("epoch_seconds") else ""
        print(f"{job['model']:22s} {job['seed']:>4} {r['status']:13s} {progress:>9s} "
              f"{str(r.get('best_epoch', '')):>7s} {r.get('valid_ap', ''):>9s} {r.get('test_ap', ''):>9s} {minutes:>6s}")
        if r["status"] in ("done", "failed"):
            continue
        per_epoch = measured.get(job_key(job))
        if per_epoch is None:
            est = probe.get("models", {}).get(job["model"], {}).get("epoch_seconds_est")
            per_epoch = est * calibration if est else None
        if per_epoch:
            remaining.append((int(r["epochs"]) - int(r.get("epochs_completed") or 0)) * per_epoch / 3600)
    slots = int(plan.get("max_parallel", 1))
    slowdown = plan.get("parallel_slowdown") or (1.0 if slots == 1 else 2.0)
    if remaining:
        wall = simulate_wall_hours(remaining, slots, slowdown)
        print(f"\nRemaining: about {wall:.0f} h ({wall / 24:.1f} days) of training, {slots} run at a time; "
              f"not-yet-measured runs use probe times x{calibration:.2f}. Power-cut downtime comes on top.")
    print(f"max_parallel={slots}  MemAvailable={mem_available_gb():.1f} GB  results: {work / 'screen_results.csv'}")


def cmd_state(args):
    """Print complete, incomplete, unstarted or missing; used by the run queue in run_screen.sh."""
    work = args.work
    plan = read_json(plan_path(work))
    if not plan:
        print("missing")
        return 0
    failed = set(read_json(work / "failed.json", []) or [])
    if all(job_key(j) in failed or job_finished(work, j) for j in plan["jobs"]):
        print("complete")
    elif not (work / "logs" / "controller.log").exists():
        print("unstarted")
    else:
        print("incomplete")


# ----------------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=28)
    p.add_argument("--models", nargs="+")
    p.add_argument("--first", nargs="+", help="models to run before all others (e.g. the GIN baseline)")
    p.add_argument("--recipe", choices=sorted(RECIPES), help="extra per-model settings for a later round")
    p = sub.add_parser("add-seeds")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p = sub.add_parser("parallel")
    p.add_argument("n", type=int)
    p.add_argument("--slowdown", type=float, help="measured per-run slowdown when 2 share the GPU (for ETA)")
    p = sub.add_parser("worker")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("probe")
    p.add_argument("--models", nargs="+")
    p.add_argument("--batches", type=int, default=150)
    sub.add_parser("run")
    sub.add_parser("status")
    sub.add_parser("csv")
    sub.add_parser("state")
    args = parser.parse_args()
    args.work = args.work.resolve()
    handlers = {"init": cmd_init, "add-seeds": cmd_add_seeds, "parallel": cmd_parallel, "worker": cmd_worker,
                "probe": cmd_probe, "run": cmd_run, "status": cmd_status, "csv": cmd_csv, "state": cmd_state}
    sys.exit(handlers[args.command](args) or 0)


if __name__ == "__main__":
    main()
