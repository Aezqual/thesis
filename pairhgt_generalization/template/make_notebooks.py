"""Builds the three PairHGT generalization notebooks from ONE template (cells/*.md, cells/*.py) and one settings cell per dataset.

    python template/make_notebooks.py            (from pairhgt_generalization/)
    python template/make_notebooks.py --run-copies DIR   (per-arm copies with ARM set, for headless runs)

Writes template/PairHGT_template.ipynb and PairHGT_peptides_func.ipynb, PairHGT_peptides_struct.ipynb, PairHGT_molhiv.ipynb. The notebooks
differ only in the settings cell (asserted below). CODE_CELLS_SHA256 in the settings cell is the SHA-256 of all other code cells (in order),
so prereg.json records exactly which code produced a run; tests/verify_generalization.py recomputes it from the notebooks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CELLS = HERE / "cells"
NOTEBOOK_VERSION = "pairhgt-generalization-v1.0"

# ---------------------------------------------------------------------------------------------------- per-dataset settings
# Recipe values from github.com/rampasek/GraphGPS configs/GPS/*.yaml (read for this notebook); pair-channel memory settings from check 12.
DATASETS = {
    "peptides_func": dict(
        title="Peptides-func (LRGB): 10 binary tasks, AP (higher is better)",
        DATASET="peptides-func", DS_TAG="peptides_func", LRGB_NAME="Peptides-func", DATA_SUBDIR="lrgb/peptides-func",
        SPLIT_SOURCE="official LRGB split (torch_geometric.datasets.LRGBDataset, splits train / val / test)",
        RECIPE_SOURCE="github.com/rampasek/GraphGPS configs/GPS/peptides-func-GPS.yaml",
        EXPECTED_SPLIT=(10873, 2331, 2331), NODE_STATS=dict(mean=150.9, tol=1.0, max=444),
        EXPECTED_STEPS_PER_EPOCH=85, EXPECTED_EMA_DECAY_5DP=0.99593, GPS_EPOCHS=200,
        GPS_CFG=dict(dataset="peptides-func", loader="lrgb", task_type="multilabel", num_tasks=10, metric="ap", higher_is_better=True,
                     node_pe="lappe", lap_k=10, lap_dim=16, lap_layers=2, rwse_steps=0, rwse_dim=0,
                     layers=4, n_heads=4, dim_hidden=96, dropout=0.0, attn_dropout=0.5, head="linear",
                     batch_size=128, base_lr=3e-4, weight_decay=0.0, clip_grad_norm=1.0, max_epoch=200, warmup_epochs=10),
        SPD_MODE="cached", SPD_MAX=None, SPD_BUCKET_EDGES=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 25, 33, 49, 65],
        PAIR_CELL_BUDGET=2_000_000, PAIR_CHECKPOINT=True,
        PUBLISHED=dict(metric="AP", mean=0.6535, sd=0.0041, n_seeds=4, params=504_362, source="GraphGPS paper (Rampasek et al., NeurIPS 2022), LRGB table"),
        EXPECTED_PARAMS={"GPS_ema": 504_442, "PairHGT": 510_314},
        TARGET_NAMES=[f"task_{i}" for i in range(10)],
    ),
    "peptides_struct": dict(
        title="Peptides-struct (LRGB): 11 regression targets, MAE (lower is better)",
        DATASET="peptides-struct", DS_TAG="peptides_struct", LRGB_NAME="Peptides-struct", DATA_SUBDIR="lrgb/peptides-struct",
        SPLIT_SOURCE="official LRGB split (torch_geometric.datasets.LRGBDataset, splits train / val / test)",
        RECIPE_SOURCE="github.com/rampasek/GraphGPS configs/GPS/peptides-struct-GPS.yaml",
        EXPECTED_SPLIT=(10873, 2331, 2331), NODE_STATS=dict(mean=150.9, tol=1.0, max=444),
        EXPECTED_STEPS_PER_EPOCH=85, EXPECTED_EMA_DECAY_5DP=0.99593, GPS_EPOCHS=200,
        GPS_CFG=dict(dataset="peptides-struct", loader="lrgb", task_type="regression", num_tasks=11, metric="mae", higher_is_better=False,
                     node_pe="lappe", lap_k=10, lap_dim=16, lap_layers=2, rwse_steps=0, rwse_dim=0,
                     layers=4, n_heads=4, dim_hidden=96, dropout=0.0, attn_dropout=0.5, head="linear",
                     batch_size=128, base_lr=3e-4, weight_decay=0.0, clip_grad_norm=1.0, max_epoch=200, warmup_epochs=10),
        SPD_MODE="cached", SPD_MAX=None, SPD_BUCKET_EDGES=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 25, 33, 49, 65],
        PAIR_CELL_BUDGET=1_000_000, PAIR_CHECKPOINT=True,   # check 12 on 2026-11-22: 1e6 measured about 15% faster than 2e6, same values
        PUBLISHED=dict(metric="MAE", mean=0.2500, sd=0.0005, n_seeds=4, params=504_459, source="GraphGPS paper (Rampasek et al., NeurIPS 2022), LRGB table"),
        EXPECTED_PARAMS={"GPS_ema": 504_539, "PairHGT": 510_411},
        TARGET_NAMES=["Inertia_mass_a", "Inertia_mass_b", "Inertia_mass_c", "Inertia_valence_a", "Inertia_valence_b", "Inertia_valence_c",
                      "length_a", "length_b", "length_c", "Spherocity", "Plane_best_fit"],
    ),
    "molhiv": dict(
        title="ogbg-molhiv (OGB): 1 binary task, ROC-AUC (higher is better)",
        DATASET="ogbg-molhiv", DS_TAG="molhiv", LRGB_NAME=None, DATA_SUBDIR="ogb/ogbg_molhiv",
        SPLIT_SOURCE="official OGB scaffold split (PygGraphPropPredDataset.get_idx_split)",
        RECIPE_SOURCE="github.com/rampasek/GraphGPS configs/GPS/ogbg-molhiv-GPS+RWSE.yaml",
        EXPECTED_SPLIT=(32901, 4113, 4113), NODE_STATS=None,
        EXPECTED_STEPS_PER_EPOCH=1029, EXPECTED_EMA_DECAY_5DP=0.99966, GPS_EPOCHS=100,
        GPS_CFG=dict(dataset="ogbg-molhiv", loader="ogb", task_type="binary", num_tasks=1, metric="rocauc", higher_is_better=True,
                     node_pe="rwse", rwse_steps=16, rwse_dim=16, lap_k=0, lap_dim=0, lap_layers=0,
                     layers=10, n_heads=4, dim_hidden=64, dropout=0.05, attn_dropout=0.5, head="san",
                     batch_size=32, base_lr=1e-4, weight_decay=1e-5, clip_grad_norm=1.0, max_epoch=100, warmup_epochs=5),
        SPD_MODE="matmul", SPD_MAX=7, SPD_BUCKET_EDGES=None,
        PAIR_CELL_BUDGET=1_000_000, PAIR_CHECKPOINT=False,
        PUBLISHED=dict(metric="ROC-AUC", mean=0.7880, sd=0.0101, n_seeds=10, params=558_625, source="GraphGPS paper (Rampasek et al., NeurIPS 2022), Table 2"),
        EXPECTED_PARAMS={"GPS_ema": 558_673, "PairHGT": 572_545},
        TARGET_NAMES=["HIV_active"],
    ),
}
PARAMS_NOTE = ("The GPS port has one atom-embedding row more than the published model: OGB 1.3.6 lists a fifth chirality value ('misc'), "
               "so the atom encoder has one extra row of width dim_hidden - dim_pe; the data never use it.")

SETTINGS = '''# ===================== SETTINGS: the only cell that differs between the three notebooks (generated by template/make_notebooks.py) =====================
# Dataset: {title}
# You normally edit only ARM, RUN_SEEDS_NOW, TIME_BUDGET_MINUTES, DEBUG_ONLY and RUN_DEBUG_FIRST. Everything below "FROZEN" is written to prereg.json.
ARM = "PairHGT"                # "GPS_ema" (control) | "PairHGT" (proposed model). No ablation arms on this dataset
SEEDS = [101, 202, 323, 432, 543]   # COMMITTED seeds, identical for both arms. Never shorten this list; use RUN_SEEDS_NOW to run fewer in one session
RUN_SEEDS_NOW = None           # None = train every seed in SEEDS. Or a subset, e.g. [101]
TIME_BUDGET_MINUTES = 90000    # stop cleanly (after a finished epoch) when this runs out. Kaggle GPU session (9 h max): set 520
DEBUG_ONLY = False             # True = run only the debug checks and stop
RUN_DEBUG_FIRST = False        # True = run the debug checks (and write prereg.json for both arms) before the real run
REQUIRE_CUDA = True
GPU_MEM_FRACTION = 0.92        # hard cap on this process's GPU memory (fraction of VRAM). None = no cap
EMPTY_CACHE_EVERY_STEPS = 50
RUN_ANALYSIS = False           # optional exploratory analysis cell at the end (reads the outputs written once by final_test)
ANALYSIS_ONLY_IF_FINISHED = True

# ---- FROZEN: dataset and its published GraphGPS recipe ({RECIPE_SOURCE}). Both arms use it unchanged; no tuning. ----
DATASET = {DATASET!r}
DS_TAG = {DS_TAG!r}            # run tags: gps_conf_<ARM>_ep<EPOCHS>_<DS_TAG>
LRGB_NAME = {LRGB_NAME!r}
DATA_SUBDIR = {DATA_SUBDIR!r}
SPLIT_SOURCE = {SPLIT_SOURCE!r}
RECIPE_SOURCE = {RECIPE_SOURCE!r}
GPS_EPOCHS = {GPS_EPOCHS!r}
GPS_CFG = {GPS_CFG}
EXPECTED_SPLIT = {EXPECTED_SPLIT!r}        # train / validation / test graphs (check 1)
NODE_STATS = {NODE_STATS!r}             # expected node-count statistics (check 1); None = only reported
EXPECTED_STEPS_PER_EPOCH = {EXPECTED_STEPS_PER_EPOCH!r}        # steps per epoch of the real training loader (check 8)
EXPECTED_EMA_DECAY_5DP = {EXPECTED_EMA_DECAY_5DP!r}        # 0.5 ** (1 / (2 * steps per epoch)), rounded to 5 decimals (check 8)

# ---- FROZEN: shortest-path buckets of the pair embedding ----
SPD_MODE = {SPD_MODE!r}           # "matmul" = molpcba search, 0..SPD_MAX hops + far | "cached" = scipy all-pairs shortest paths once per graph, int8 bucket matrices
SPD_MAX = {SPD_MAX!r}
SPD_BUCKET_EDGES = {SPD_BUCKET_EDGES!r}   # lower edges of the buckets; the last bucket also holds disconnected pairs

# ---- memory scheduling of the pair channel (same maths; chosen from the worst-batch measurement of check 12; not part of the config hash) ----
PAIR_CELL_BUDGET = {PAIR_CELL_BUDGET:_}      # graphs of a batch are processed in size-sorted chunks of at most this many pair cells
PAIR_CHECKPOINT = {PAIR_CHECKPOINT!r}           # recompute each chunk's pair computation in the backward pass (less memory, same values and gradients)

# ---- reference numbers ----
PUBLISHED = {PUBLISHED!r}
PARAMS_NOTE = {PARAMS_NOTE!r}
EXPECTED_PARAMS = {EXPECTED_PARAMS!r}   # measured parameter counts of this port (asserted in the model cell)
TARGET_NAMES = {TARGET_NAMES!r}
CODE_CELLS_SHA256 = {CODE_CELLS_SHA256!r}   # SHA-256 of all other code cells (written by make_notebooks.py; recorded in prereg.json)
'''


def _fmt_cfg(d: dict) -> str:
    items = ", ".join(f"{k}={v!r}" for k, v in d.items())
    return f"dict({items})"


def template_cells() -> list[tuple[str, str]]:
    """(kind, source) of the shared cells in order; the settings cell goes after the title (position 1)."""
    out = []
    for p in sorted(CELLS.iterdir()):
        if p.suffix == ".md":
            out.append(("markdown", p.read_text().rstrip("\n")))
        elif p.suffix == ".py":
            out.append(("code", p.read_text().rstrip("\n")))
    return out


def code_hash(cells: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for kind, src in cells:
        if kind == "code":
            h.update(src.encode()); h.update(b"\n# ---- cell ----\n")
    return h.hexdigest()


def settings_for(key: str, chash: str) -> str:
    s = dict(DATASETS[key])
    s["GPS_CFG"] = _fmt_cfg(s["GPS_CFG"])
    return SETTINGS.format(PARAMS_NOTE=PARAMS_NOTE, CODE_CELLS_SHA256=chash, **s).rstrip("\n")


def build(nb_cells, settings_src) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "pygments_lexer": "ipython3"}, "pairhgt": {"notebook_version": NOTEBOOK_VERSION}}
    cells = [nb_cells[0], ("code", settings_src)] + nb_cells[1:]
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src) for kind, src in cells]
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i:02d}"          # stable ids, so the notebooks compare cell by cell
    return nb


def run_copies(out_dir: Path):
    """Per-arm copies for headless runs (src/run_notebook.py): only ARM in the settings cell differs, so the code-cell hash is unchanged."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in DATASETS:
        nb = nbformat.read(ROOT / f"PairHGT_{key}.ipynb", as_version=4)
        for arm in ("GPS_ema", "PairHGT"):
            src = nb.cells[1].source
            assert 'ARM = "PairHGT"' in src
            nb2 = nbformat.from_dict(json.loads(json.dumps(nb)))
            nb2.cells[1].source = src.replace('ARM = "PairHGT"', f'ARM = "{arm}"', 1)
            path = out_dir / f"PairHGT_{key}__{arm}.ipynb"
            nbformat.write(nb2, path)
            print(f"  wrote {path}")


def main():
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--run-copies":
        run_copies(Path(sys.argv[2]).expanduser())
        return
    cells = template_cells()
    chash = code_hash(cells)
    out = {}
    tmpl = SETTINGS.replace("{title}", "set per dataset by make_notebooks.py").replace("{CODE_CELLS_SHA256!r}", repr(chash))
    nbformat.write(build(cells, tmpl), HERE / "PairHGT_template.ipynb")
    for key in DATASETS:
        nb = build(cells, settings_for(key, chash))
        path = ROOT / f"PairHGT_{key}.ipynb"
        nbformat.write(nb, path)
        out[key] = nb
    base = out["peptides_func"]
    for key, nb in out.items():
        assert len(nb.cells) == len(base.cells)
        diff = [i for i, (a, b) in enumerate(zip(nb.cells, base.cells)) if a.source != b.source]
        assert diff in ([], [1]), f"{key}: notebooks differ outside the settings cell: {diff}"
    print(f"code cells SHA-256 {chash}")
    for key in DATASETS:
        print(f"  wrote PairHGT_{key}.ipynb ({len(out[key].cells)} cells; differs from the others only in cell 1)")
    (HERE / "code_cells_sha256.txt").write_text(chash + "\n")


if __name__ == "__main__":
    main()
