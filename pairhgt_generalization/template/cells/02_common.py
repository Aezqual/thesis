# ===================== FROZEN PROTOCOL, ARMS AND PATHS (identical in the three notebooks; the dataset is chosen in the settings cell above) =====================
import os, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # only so that the debug cell's resume check can switch cuBLAS to deterministic mode; no precision setting changes
SESSION_START_TIME = time.time()
from pathlib import Path

EMA_ENABLED = True               # raw and EMA weights are both tracked in EVERY arm; EMA is compared only with EMA, raw only with raw
EMA_HALF_LIFE_EPOCHS = 2.0       # decay = 0.5 ** (1 / (2 * steps_per_epoch)), steps from the real training loader (set in the data cell); warm-up min(decay, (1 + n) / (10 + n))
PROTOCOL = "v2_test_once"        # test split is NOT evaluated during training; it is evaluated exactly once per weight type after training (final_test)
NOTEBOOK_VERSION = "pairhgt-generalization-v1.0"
USED_SEEDS = ()                  # no exploratory runs exist on these datasets, so every committed seed is fresh
assert RUN_SEEDS_NOW is None or set(RUN_SEEDS_NOW) <= set(SEEDS), "RUN_SEEDS_NOW must be a subset of SEEDS"
assert not (set(SEEDS) & set(USED_SEEDS))
assert GPS_EPOCHS == GPS_CFG["max_epoch"], "GPS_EPOCHS is the recipe's epoch count; it is not a free setting here"

# ---- metric and its direction (from the recipe) ----
METRIC = GPS_CFG["metric"]                                   # "rocauc" | "ap" | "mae"
HIGHER_IS_BETTER = bool(GPS_CFG["higher_is_better"])
METRIC_LABEL = {"ap": "AP", "rocauc": "ROC-AUC", "mae": "MAE"}[METRIC]
DIRECTION = "higher is better" if HIGHER_IS_BETTER else "lower is better"
TASK_TYPE = GPS_CFG["task_type"]                             # "binary" | "multilabel" | "regression"
assert TASK_TYPE in ("binary", "multilabel", "regression") and (TASK_TYPE == "regression") == (not HIGHER_IS_BETTER)
CHECKPOINT_RULE = (f"best validation {METRIC_LABEL} ({'highest' if HIGHER_IS_BETTER else 'lowest'} value; strict improvement, first epoch on ties); "
                   "raw and EMA weights each use their own validation curve")
REPORT_METRIC = f"test {METRIC_LABEL} ({DIRECTION}) of the checkpoint chosen on validation {METRIC_LABEL}"

# ---- architecture (PairHGT = GPS + a small 16-d pair channel, no triplets; the molpcba settings, unchanged) ----
PAIR_DIM = 16                  # width of the pair embedding (shortest-path-distance bucket + bond type)
TRIPLET_HEADS = 4
PAIR_DROPOUT = 0.1
ARMS = {
    "GPS_ema": dict(VARIANT="gps", VALUE_GATE=False, PAIR_BIAS=False, TRIPLET_LAYERS=()),     # control: plain GPS + the same EMA
    "PairHGT": dict(VARIANT="triag", VALUE_GATE=True, PAIR_BIAS=True, TRIPLET_LAYERS=()),     # proposed model: pair bias + write-back + value gate
}
REPORT_NAME = {"GPS_ema": "GPS + EMA", "PairHGT": "PairHGT"}
LEGACY_ARM_NAME = {"GPS_ema": "GPS_ema", "PairHGT": "A_notrip"}
MAIN_ARMS = ("GPS_ema", "PairHGT")
assert ARM in ARMS, f"ARM must be one of {list(ARMS)} (no ablation arms on these datasets)"
globals().update(ARMS[ARM])
if ARM == "PairHGT":
    assert VARIANT == "triag" and PAIR_BIAS and VALUE_GATE and len(TRIPLET_LAYERS) == 0 and PAIR_DIM == 16

# ---- shortest-path buckets of the pair embedding ----
if SPD_MODE == "matmul":       # molpcba code path: breadth-first search by boolean matrix products, buckets 0..SPD_MAX hops and one for "farther or disconnected"
    N_SPD_BUCKETS = SPD_MAX + 2
    assert not SPD_BUCKET_EDGES
else:                          # "cached": all-pairs shortest paths once per graph (scipy csgraph), bucket ids cached as int8, gathered per chunk
    assert SPD_MODE == "cached" and SPD_BUCKET_EDGES[0] == 0 and list(SPD_BUCKET_EDGES) == sorted(SPD_BUCKET_EDGES)
    N_SPD_BUCKETS = len(SPD_BUCKET_EDGES)                    # the last bucket holds every distance >= its lower edge AND disconnected pairs (molpcba convention)
    assert N_SPD_BUCKETS < 127

def build_cfg(arm):
    """Full configuration of one arm on this dataset: the GPS recipe plus the pair-channel switches of that arm."""
    a = ARMS[arm]
    pair_on = a["VARIANT"] == "triag"
    return dict(GPS_CFG, max_epoch=int(GPS_EPOCHS), variant=a["VARIANT"], pair_channel=pair_on, pair_dim=int(PAIR_DIM), triplet_heads=int(TRIPLET_HEADS),
                triplet_layers=[int(i) for i in (a["TRIPLET_LAYERS"] if pair_on else ())], pair_dropout=float(PAIR_DROPOUT),
                spd_mode=SPD_MODE, spd_max=(int(SPD_MAX) if SPD_MODE == "matmul" else None), spd_bucket_edges=(list(SPD_BUCKET_EDGES) if SPD_MODE == "cached" else None),
                n_spd_buckets=int(N_SPD_BUCKETS), pair_cell_budget=int(PAIR_CELL_BUDGET), pair_checkpoint=bool(PAIR_CHECKPOINT),
                value_gate=bool(a["VALUE_GATE"] and pair_on), pair_bias=bool(a["PAIR_BIAS"] and pair_on))

CFG = build_cfg(ARM)
assert CFG["pair_dim"] % CFG["triplet_heads"] == 0
TECHNIQUE = "PAIRHGT" if VARIANT == "triag" else "GPS"
MODEL_LABEL = (f"{REPORT_NAME[ARM]}: GPS + pair channel (pair bias + write-back, value gate) [arm {ARM}]" if VARIANT == "triag" else f"GPS (plain) + EMA [arm {ARM}]")
PAIR_ON = VARIANT == "triag"
RUN_FULL = not DEBUG_ONLY
SAFETY_BUFFER_MINUTES = 5

IS_KAGGLE = Path("/kaggle").exists()
RUN_TAG = f"gps_conf_{ARM}_ep{GPS_EPOCHS}_{DS_TAG}"          # never collides with the molpcba folders (..._molpcba)
DEADLINE = SESSION_START_TIME + max(TIME_BUDGET_MINUTES - SAFETY_BUFFER_MINUTES, 1) * 60

if IS_KAGGLE:
    BASE_DIR = Path("/kaggle/working")          # the only writable location; /kaggle/input is read-only
    NUM_WORKERS = 3
elif os.name == "nt":
    BASE_DIR = Path(r"D:\ADIBA-CAPSTONE")       # home PC (same base as the molpcba notebook; different run tags)
    NUM_WORKERS = 2
else:
    BASE_DIR = Path.home() / "thesis" / "outputs" / "pairhgt"   # lab PC (same base as the molpcba notebook; different run tags)
    NUM_WORKERS = 2

DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / f"cache_{DS_TAG}"        # RWSE / LapPE / shortest-path caches of THIS dataset (the molpcba cache is never touched)
RESTORE_DIR = BASE_DIR / "restore_from"
CHECKPOINT_ROOT = BASE_DIR / "checkpoints"
CHECKPOINT_DIR = CHECKPOINT_ROOT / RUN_TAG
OUTPUT_DIR = BASE_DIR / "outputs" / RUN_TAG
DEBUG_DIR = OUTPUT_DIR / "debug"
CONF_OUT_DIR = BASE_DIR / "outputs" / f"confirmatory_{DS_TAG}"     # manifest, paired comparison, curves and cost table of THIS dataset
SUMMARY_DIR = BASE_DIR / "outputs" / "confirmatory_all_datasets"   # cross-dataset table (reads the molpcba folders read-only)
LOG_DIR = BASE_DIR / "logs"
for _d in (DATA_DIR, CACHE_DIR, RESTORE_DIR, CHECKPOINT_DIR, OUTPUT_DIR, DEBUG_DIR, CONF_OUT_DIR, SUMMARY_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----- Thermal guard: pause above THERMAL_LIMIT_C until the GPU is back under THERMAL_RESUME_C (as in the molpcba notebook) -----
THERMAL_LIMIT_C, THERMAL_RESUME_C = 95, 88
THERMAL_CHECK_EVERY_STEPS = 100

def time_left():
    return DEADLINE - time.time()

print(f"{TECHNIQUE} | {DATASET} | protocol {PROTOCOL} | IS_KAGGLE={IS_KAGGLE} ARM={ARM} SEEDS={SEEDS} DEBUG_ONLY={DEBUG_ONLY} RUN_DEBUG_FIRST={RUN_DEBUG_FIRST} | RUN_TAG={RUN_TAG}")
print(f"Model = {MODEL_LABEL}, {GPS_EPOCHS} epochs | metric {METRIC_LABEL} ({DIRECTION}) | pair dim {PAIR_DIM}, pair bias {CFG['pair_bias']}, value gate {CFG['value_gate']}, "
      f"SPD {SPD_MODE} ({N_SPD_BUCKETS} buckets) | pair cell budget {PAIR_CELL_BUDGET:,}, pair checkpointing {PAIR_CHECKPOINT}")
print(f"checkpoint rule: {CHECKPOINT_RULE} | BASE_DIR={BASE_DIR} | NUM_WORKERS={NUM_WORKERS}")
