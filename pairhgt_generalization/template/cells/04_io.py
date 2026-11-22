# --- Power-cut-safe IO, thermal guard, seeding ---

def replace_with_retry(src, dst, tries=8):
    """os.replace that survives Windows antivirus / indexer briefly locking a file."""
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.5 * (k + 1))

def atomic_json_dump(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(tmp, path)

def safe_torch_save(obj, path):
    """Write to .tmp, force it to disk, keep the previous good file as .prev, then swap. A power cut at any point
    leaves either the new file, or the old file under .prev, never a half-written one."""
    path = Path(path)
    tmp, prev = path.with_suffix(".tmp"), path.with_suffix(".prev")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        replace_with_retry(path, prev)
    replace_with_retry(tmp, path)

def safe_torch_load(path, map_location="cpu"):
    """Load the main file; if it is missing or corrupt, fall back to the .prev copy (loses one epoch, not the run)."""
    path = Path(path)
    for cand in (path, path.with_suffix(".prev")):
        if cand.exists():
            try:
                return torch.load(cand, map_location=map_location, weights_only=False)
            except Exception as e:
                print(f"  could not read {cand.name} ({type(e).__name__}); trying fallback")
    return None

def safe_npz_save(path, **arrays):
    """Atomic .npz write (tmp file, fsync, swap). Predictions are saved with this, so a power cut never leaves a half-written file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(tmp, path)

def gpu_temp_c():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], timeout=10)
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None

def thermal_guard():
    """Home PC only. Returns the temperature it saw (or None). Blocks while the GPU is above the limit."""
    if IS_KAGGLE or DEVICE.type != "cuda":
        return None
    t = gpu_temp_c()
    if t is None or t < THERMAL_LIMIT_C:
        return t
    print(f"  GPU at {t} C (limit {THERMAL_LIMIT_C}), pausing until it cools below {THERMAL_RESUME_C} C ...")
    t0 = time.time()
    while t is not None and t > THERMAL_RESUME_C:
        time.sleep(20)
        t = gpu_temp_c()
    print(f"  GPU cooled down after {time.time()-t0:.0f}s, continuing.")
    return t

def set_seed(seed):   # same effect as torch_geometric.seed_everything in the official main.py
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(s["cuda"])
        except Exception:
            pass

def _clean(o):
    """Make numpy / NaN values JSON-safe (NaN -> null)."""
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (o != o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o

# Startup thermal check (home PC): an idle GPU well above ~60 C means poor airflow; the guard still protects the run.
if not IS_KAGGLE and DEVICE.type == "cuda":
    _t = gpu_temp_c()
    if _t is None:
        print("Thermal check: nvidia-smi not readable, the thermal guard is OFF for this run.")
    else:
        print(f"Thermal check: GPU at {_t} C now | pause above {THERMAL_LIMIT_C} C, resume below {THERMAL_RESUME_C} C")
        if _t >= THERMAL_RESUME_C:
            print("  GPU is already hot before starting; waiting for it to cool.")
            thermal_guard()