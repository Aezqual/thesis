# --- Pre-registration (prereg.json) and shared helpers for the reporting cells ---
# Written BEFORE the first epoch (the debug cell writes it for both arms). It fixes the dataset, split, task, metric and direction, the recipe, the EMA decay,
# the shortest-path buckets, the checkpoint rule, the seeds, the notebook version and a hash of the code cells. A later run with different frozen values
# raises an error; seeds may only be ADDED (recorded as an amendment with its time), never replaced.

def tag_for(arm, epochs=None, ds_tag=None):
    return f"gps_conf_{arm}_ep{GPS_EPOCHS if epochs is None else epochs}_{DS_TAG if ds_tag is None else ds_tag}"

def run_dir(arm, seed, epochs=None, ds_tag=None):
    return CHECKPOINT_ROOT / tag_for(arm, epochs, ds_tag) / f"seed{seed}"

def read_progress(arm, seed, epochs=None, ds_tag=None):
    try:
        return json.load(open(run_dir(arm, seed, epochs, ds_tag) / "progress.json"))
    except (OSError, ValueError):
        return None

def sha16(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None

SPLIT_INFO = dict(source=SPLIT_SOURCE, train=len(train_ds), valid=len(val_ds), test=len(test_ds))
HASH_EXCLUDED_KEYS = ("pair_cell_budget", "pair_checkpoint")   # memory scheduling only (same maths); the values used are recorded in prereg 'exec_settings' and in progress.json

def frozen_config(arm):
    rc = build_cfg(arm)
    return dict(notebook_version=NOTEBOOK_VERSION, protocol=PROTOCOL, dataset=DATASET, split=SPLIT_INFO, task_type=TASK_TYPE, metric=METRIC,
                higher_is_better=HIGHER_IS_BETTER, direction=DIRECTION, arm=arm, epochs=int(GPS_EPOCHS), ema_enabled=bool(EMA_ENABLED),
                ema_half_life_epochs=float(EMA_HALF_LIFE_EPOCHS), ema_steps_per_epoch=int(STEPS_PER_EPOCH), ema_decay=float(EMA_DECAY),
                checkpoint_rule=CHECKPOINT_RULE, report_metric=REPORT_METRIC, recipe_source=RECIPE_SOURCE, code_cells_sha256=CODE_CELLS_SHA256,
                config={k: v for k, v in rc.items() if k not in HASH_EXCLUDED_KEYS})

def config_hash(arm):
    return hashlib.sha256(json.dumps(frozen_config(arm), sort_keys=True, default=str).encode()).hexdigest()[:16]

FROZEN_CONFIG, CONFIG_HASH = frozen_config(ARM), config_hash(ARM)

def write_prereg(arm=None):
    """Create outputs/<tag>/prereg.json for `arm` (or check it against the existing one). Returns the dict. Send this file to the supervisor BEFORE the run."""
    arm = ARM if arm is None else arm
    out_dir = BASE_DIR / "outputs" / tag_for(arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "prereg.json"
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    fz, h = frozen_config(arm), config_hash(arm)
    new = dict(schema="pairhgt_generalization_prereg_v1", report_name=REPORT_NAME[arm], legacy_arm_name=LEGACY_ARM_NAME[arm], frozen=fz, config_hash=h,
               seeds=[int(s) for s in SEEDS], excluded_exploratory_seeds=list(USED_SEEDS),
               exec_settings=dict(pair_cell_budget=int(PAIR_CELL_BUDGET), pair_checkpoint=bool(PAIR_CHECKPOINT), num_workers=NUM_WORKERS, gpu_mem_fraction=GPU_MEM_FRACTION),
               published_gps=PUBLISHED, gpus_seen=[ENV_INFO["gpu"]], torch=ENV_INFO.get("torch"), written=now, amendments=[])
    if not path.exists():
        atomic_json_dump(_clean(new), path)
        print(f"prereg.json written: {path}  (config hash {h}, seeds {new['seeds']})")
        return new
    old = json.load(open(path))
    if old["config_hash"] != h:
        raise RuntimeError(f"The frozen configuration changed since prereg.json was written ({old['config_hash']} -> {h}). "
                           f"Restore the settings, or start a NEW tag/folder if the change is intended and should be disclosed.\n  was: {old['frozen']}\n  now: {fz}")
    added = [s for s in new["seeds"] if s not in old["seeds"]]
    dropped = [s for s in old["seeds"] if s not in new["seeds"]]
    if dropped:
        raise RuntimeError(f"Seeds {dropped} are in prereg.json but not in SEEDS now. Seeds may be added, not removed.")
    if added:
        old["amendments"].append(dict(time=now, added_seeds=added, note="seeds added after the original prereg; write the reason in the report"))
        old["seeds"] = old["seeds"] + added
    if ENV_INFO["gpu"] not in old.get("gpus_seen", []):
        old.setdefault("gpus_seen", []).append(ENV_INFO["gpu"])
    atomic_json_dump(_clean(old), path)
    print(f"prereg.json checked: configuration identical (hash {h}); seeds {old['seeds']}" + (f"; amended with {added}" if added else ""))
    return old

def sample_sd(xs):
    xs = [float(x) for x in xs if x == x]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")       # sample SD (ddof=1) everywhere
