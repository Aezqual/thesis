# Changes from the molpcba notebook

Reference: `~/thesis/pairhgt/ConfirmatoryPhase-Arm-PairHGT.ipynb` (`pairhgt-confirmatory-v2.0`, protocol v2 "test once"). That notebook, its run folders and its outputs were only read, never changed. The new notebooks are generated from `template/cells/` by `template/make_notebooks.py`; they differ only in the settings cell (cell 1).

Every difference is listed below with its reason. Code that is not listed here is the molpcba code, carried over unchanged:

- the GatedGCN layer, the GPS layer, `PairPlan`, the pair layer's attention, bias, write-back, gate and pair FFN;
- the triplet block (unused);
- the EMA class and its warm-up `min(decay, (1 + n) / (10 + n))`, applied to all float state including BatchNorm;
- the cosine-with-warm-up schedule, applied per epoch;
- one gradient clip and AdamW;
- the masked BCE;
- the power-cut-safe IO (`.tmp`, then `fsync`, then a `.prev` copy), the thermal guard (95 °C pause, 88 °C resume), seeding and RNG state saving;
- `final_test`'s structure (the only test evaluation, a validation re-check, two passes, no second call);
- `prereg.json`'s refuse-on-change and seeds-only-added logic;
- the Kaggle, home-PC and lab-PC paths.

## 1. Dataset-determined changes (prompt sections 2 and 3)

| # | What | molpcba | Here | Reason |
|---|---|---|---|---|
| 1 | Dataset and loader | `PygGraphPropPredDataset("ogbg-molpcba")` | molhiv: the same OGB loader with the scaffold split. Peptides: PyG `LRGBDataset` (train, val, test), concatenated into one collated `GraphList` (train, then val, then test) | Official loaders and splits (prompt section 2). Concatenating lets the rest of the code index one storage exactly as for OGB. |
| 2 | Recipe | GraphGPS molpcba config | Each dataset's GraphGPS config (`configs/GPS/ogbg-molhiv-GPS+RWSE.yaml`, `peptides-func-GPS.yaml`, `peptides-struct-GPS.yaml`), the same for both arms; values are in the settings cell | No tuning (prompt rule 5). |
| 3 | Task type, loss | Multilabel BCE over observed entries | `TASK_TYPE`: binary (molhiv: the same masked BCE, which equals GraphGym's BCE for one task without missing labels), multilabel (Peptides-func: the same masked BCE), regression (Peptides-struct: `nn.L1Loss`, as `graphgps/loss/l1.py`) | Prompt section 3. |
| 4 | Metric | OGB-rule AP | molhiv: `Evaluator("ogbg-molhiv")` ROC-AUC. Peptides-func: the GraphGPS `eval_ap` (identical to the molpcba function). Peptides-struct: `sklearn.mean_absolute_error` (GraphGPS `CustomLogger.regression`) | Prompt section 2. |
| 5 | Selection direction | Highest validation AP (`np.argmax`, strict `>`) | `HIGHER_IS_BETTER` from the metric; `best_index()` / `is_better()` (first epoch on ties, NaN never selected) are used by the training loop, `final_test`'s re-check, the reporting cells and the paired comparison. Seeds in favour count negative differences for MAE. | Prompt section 3 (MAE is lower-is-better). |
| 6 | History and result keys | `val_ap`, `test_ap`, `ema_val_ap`, `ema_test_ap`; `final.raw.test_ap` | `val_metric`, `test_metric`, `ema_val_metric`, `ema_test_metric`; `final.<raw\|ema>.test_metric`; `progress.json` also stores `dataset`, `metric` and `higher_is_better`. Saved outputs: `val_pred` / `test_pred` with `pred_kind` (logits or predictions) | "AP" would be wrong for ROC-AUC and MAE. The cross-dataset cell reads both schemas (molpcba stays as it is). |
| 7 | Node positional encoding | RWSE, 16 steps, 20 dims, BatchNorm on the raw values | molhiv: RWSE, 16 steps, **16** dims, BatchNorm (config `dim_pe: 16`, `raw_norm_type: BatchNorm`). Peptides: new `LapPEDeepSet`, a port of `LapPENodeEncoder` with DeepSet, 2 layers, 16 dims, no raw normalisation, sign flips in training only (one random sign per eigenvector for the whole batch, as in the official code) | Recipe. |
| 8 | LapPE precomputation | none | `lap_pe_one`: L = D − A of the undirected graph without self loops (`laplacian_norm: none`), built in float32 because that is `get_laplacian`'s default dtype, so the official `np.linalg.eigh` also runs in float32. The 10 smallest eigenpairs, L2 eigenvector normalisation, NaN padding below 10 nodes. Computed once and cached in `data/cache_<ds>/lappe_*.pt`. | Official `compute_posenc_stats` / `get_lap_decomp_stats`; the prompt asks to compute it once and cache it. |
| 9 | Prediction head | Linear (`gnn.head: default`, `layers_post_mp: 1`) | Peptides: the same linear head. molhiv: `make_head("san")`, the SAN head with L = 2 hidden layers (64 → 32 → 16 → 1) | Recipe. GraphGPS builds the SAN head as `GNNHead(dim_in, dim_out)`, so L is always the class default 2; the config's `layers_post_mp: 3` is not used (its comment says so). |
| 10 | EMA decay | 0.9995 | `0.5 ** (1 / (2 * steps_per_epoch))` with steps from the real training loader: molhiv 1029 steps gives 0.99966, Peptides 85 steps give 0.99593. Recorded in `prereg.json` together with the half-life and the step count. | Prompt section 3. 0.9995 would give a half-life of 16.3 epochs on Peptides. |
| 11 | Shortest-path buckets | `shortest_path_buckets` by boolean matrix products, 0 to 7 hops plus "farther or disconnected" (9 buckets) | molhiv: unchanged (`SPD_MODE = "matmul"`). Peptides (`SPD_MODE = "cached"`): all-pairs shortest paths once per graph (`scipy.sparse.csgraph.shortest_path`, unweighted), mapped to 16 buckets (0 to 8 exactly; 9 to 12; 13 to 16; 17 to 24; 25 to 32; 33 to 48; 49 to 64; over 64 together with disconnected). They are cached as int8 n × n blocks (`data.spd`, 464 MB per Peptides dataset), with each node's local index (`data.lid`), and gathered per chunk by `cached_buckets()`. The gather uses `lid`, so it is correct for any node order. `pair_spd` has 16 rows instead of 9. | Prompt section 3. The molpcba code merges "farther" with "disconnected", and that convention is kept. |
| 12 | Pair-cell budget, recomputation | 1,000,000 cells per chunk, no recomputation | `PAIR_CELL_BUDGET` and the new `PAIR_CHECKPOINT` are chosen from the worst-batch measurement (check 12). With `PAIR_CHECKPOINT`, each chunk's pair computation is recomputed in the backward pass (`torch.utils.checkpoint`, random state preserved), which gives the same values and gradients (check A2: gradient difference 1e-16 in float64). Both settings are memory scheduling only; like the molpcba budget, they are kept out of the configuration hash and recorded in `exec_settings` and `progress.json`. | The 128 largest peptides have 20.4 M pair cells per batch (about 20 times a molpcba batch). The autograd tape of the pair channel would not fit in 16 GB without recomputation, and the budget alone cannot reduce it. |
| 13 | Seeds | 101, 202, 323, 432, 543; exploratory seeds excluded | The same 5 seeds, all fresh for these datasets (`USED_SEEDS = ()`) | Prompt section 3. |
| 14 | Arms | `GPS_ema`, `PairHGT` and 2 ablation arms; `ABLATION_RULE_MARGIN` | `GPS_ema` and `PairHGT` only; no ablation rule | Prompt rule 4. |

## 2. Changes needed for the checks of section 4

| # | What | Reason |
|---|---|---|
| 15 | `EpochShuffleSampler`: shuffled training order that depends only on (seed, epoch); every DataLoader gets its own `torch.Generator` | In molpcba, the training loader drew its shuffle and worker seeds from the global random state, and a persistent loader draws the worker seed only once per process. A resumed process therefore consumed the random state differently, and dropout masks diverged, so a resumed run was not bit-identical to an uninterrupted one. Now the loaders never touch the global state, and check 10 can require bit-identity. |
| 16 | `os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")` in the common cell | Lets check 10 switch cuBLAS to deterministic mode. It sets only the cuBLAS workspace size; precision settings (TF32 on, as in molpcba) are unchanged. |
| 17 | `SIMULATE_CRASH` / `SimulatedPowerCut` in `train_epoch`; `max_steps`; `run_seed(..., return_state=True)` | Check 10 (a power cut 30 steps into an epoch) and the cost probe. They are inactive in a normal run. |
| 18 | Debug cell rewritten as checks A1, 1 to 13 and A2, run by `run_debug()` with `CheckLog`, which prints PASS or FAIL and the time for each check and stops on any FAIL. CPU checks run first. All molpcba self-tests are kept (A1, A2); the one-task smoke run is replaced by the 256-graph test-once run (check 9). | Prompt section 4. |
| 19 | `prereg.json`, which the debug cell writes for both arms once every check has passed, now also records the dataset, split sizes and source, task type, metric and direction, EMA half-life, steps and decay, bucket mode and edges, recipe source, and a SHA-256 of the code cells (`CODE_CELLS_SHA256`, written by `make_notebooks.py` and recomputed by the test script) | Prompt section 5. Any edit of a code cell changes the hash, so the existing `prereg.json` then refuses the run. |

## 3. Paths and outputs

| # | What | Reason |
|---|---|---|
| 20 | The same base folder as molpcba on every machine (lab PC `~/thesis/outputs/pairhgt`, home `D:\ADIBA-CAPSTONE`, Kaggle `/kaggle/working`); run tags `gps_conf_<ARM>_ep<EPOCHS>_<ds>` | Prompt rule 2 (nothing collides with `..._molpcba`). |
| 21 | Per-dataset caches `data/cache_<ds>/`, comparison outputs `outputs/confirmatory_<ds>/`, cross-dataset outputs `outputs/confirmatory_all_datasets/` | The molpcba `cache_gps_repro` and `outputs/confirmatory` are never written to. |
| 22 | Kaggle: `prepare_data_root()` reuses an attached copy of the dataset folder; caches are not written on Kaggle (recomputing takes about a minute) | Keeps the Kaggle output small, as molpcba did for RWSE. |

## 4. Reporting

| # | What | Reason |
|---|---|---|
| 23 | Per-seed table, validation curves, run manifest and cost table use the metric's name and direction; the curves mark the best epoch in that direction | Prompt section 6. |
| 24 | Paired comparison: PairHGT minus GPS + EMA, sample SD, 95% t-interval (df n − 1), p value, seeds in favour (direction-aware); for MAE it states that negative is better. The planning line uses the paired t with the observed SD of the differences. | Prompt section 6. |
| 25 | New GPS sanity line: our GPS raw test mean ± SD next to the published GPS number, flagged when the gap exceeds 2 published SDs | Prompt section 6. |
| 26 | New `summary_all_datasets`: reads all four datasets (molpcba read-only, with its `test_ap` keys) and writes a CSV and a boxed LaTeX table (lines on every cell, 4 decimals, no colour) with the difference in units of the published GPS SD | Prompt section 6. The test script checks that it reproduces the verified molpcba EMA result: +0.0082 [+0.0039, +0.0124], 5 of 5 seeds. |
| 27 | Analysis cell reads the outputs written by `final_test` for raw and EMA weights and never recomputes them. Classification uses the molpcba analysis (per-task table, pooled ROC and PR, calibration, most confident mistakes, inference time). Peptides-struct gets predicted vs true and a residual histogram per target, plus MAE per target. | Prompt section 6 (optional, exploratory). |

## 5. Where the official GraphGPS code was followed over the prompt

The prompt and the official code agree on every recipe value in section 2:

- layers, width, heads, dropout and attention dropout;
- batch size, learning rate, weight decay, epochs and warm-up epochs (Peptides 10, molhiv 5);
- clipping, pooling and heads.

The prompt's description was completed from the official code in these places:

1. **RWSE on molhiv:** the official encoder also applies BatchNorm to the 16 raw random-walk values (`raw_norm_type: BatchNorm`). It is included here, as it is in molpcba.
2. **LapPE details:**
   - "Laplacian normalisation" means `laplacian_norm: none` (L = D − A), and "eigenvector normalisation" means L2.
   - The eigendecomposition runs in float32, as in the official code.
   - Padding uses NaN, which the encoder masks.
   - The sign flip is one random sign per eigenvector, shared by the whole batch.
3. **The SAN head** has 2 hidden layers. The config's `layers_post_mp: 3` is not used for `san_graph`; the prompt's "64 to 32 to 16 to 1" agrees.
4. **Published parameter counts:**
   - GraphGPS reports 558,625 for molhiv, 504,362 for Peptides-func and 504,459 for Peptides-struct.
   - This port has one more atom-embedding row in each case: +48 for molhiv and +80 for the Peptides datasets (0.009% and 0.016%).
   - The extra row exists because OGB 1.3.6 lists a fifth chirality value, "misc", which the data never use (check 7). BoundFormer v2.1.1, on this machine, reports the same differences.
5. **molhiv loss and metric:** GraphGPS trains with GraphGym's binary BCE and logs `torchmetrics` AUROC. This port uses the OGB evaluator, as the prompt asks. Both compute the same ROC-AUC (check 3 compares the evaluator with `sklearn`).
