# Review fixes to the molbench V7.1 package (2026-10-15)

The package in this folder is the V7.1 code from `notebooks/19returns/19returns.ipynb` with the
changes below. The untouched original is archived in
`outputs/archive/molbench_19_pcba_configA/molbench_source/molbench` (fingerprint `2b7cc474…`).
This version's fingerprint is `471bba9f…` (`common.source_digest()`; it hashes the `*.py` files only).
The first review round alone was `2769086d…`, archived in `outputs/archive/molbench_source_review1`.

The fixes come from two independent code reviews (Claude and Codex) of the 12-model molpcba screen.

## Model fixes: config switches, off by default

With all switches off, every model builds the same weights and gives bit-identical outputs to
the original. g08 is the only exception, at about 2e-7, because of the reordered sum described below.
This was verified on CPU for all ten custom GNNs.

| Switch | Models | What it changes | Why |
|---|---|---|---|
| `virtual_per_depth` | g01–g10 | One virtual-node normalisation per depth (`virtual_norms`, layers − 1 of them) and no virtual-node update after the last layer | One BatchNorm was shared by all depths. Training normalised each depth with its own batch statistics, but evaluation used one cross-depth running average. Measured on the archived g09 checkpoint: batch means 0.26–0.62 sd off the evaluation statistics, variance ratios 0.12–1.83. The final update was never read but still changed those statistics. OGB's own virtual node uses a separate normalisation per depth and no final update. |
| `exact_params` | g01–g10 | Unused weights are not built: g08's replaced output head, JK weights outside g01, triangle weights in g07, recycling weights outside g10 | Parameter counts in the results now equal trained parameters. g08's count was 1.9% too high before. |
| `diffusion_bond_values` | g04 | Adds a learned bond term to the diffusion messages (`edge_value`, a bias-free d×d linear map per layer, +450k parameters) | Bond features only entered as weights normalised per destination atom, so they cancelled completely for atoms with one neighbour and never entered message values. |

## Changes without switches: same results, less work

- `TaskReadout` (g08) computes `sum_i w_it (h_i · W_t)` instead of pooling to an `[atoms, 128, hidden]` tensor first. This is the same quantity with a different floating-point summation order, and it removes g08's 7.3 GB memory peak.
- `PairRefiner` (g07, g09, g10) assembles all path matrices on the CPU and copies them to the GPU once per batch, instead of once per graph. The values are identical.
- `collate(..., need_reverse=...)` builds the reverse-edge index only for g03, which is the only model that reads it. The other fields are identical.

## Second review round (2026-10-15, 18:25 restart)

These were set before any run of the fixed models had produced a result, so no validation or test
score informed them. The screen driver applies them (`REVIEW2_SETTINGS` in `src/screen_pcba.py`).

| Setting | Models | Change | Why |
|---|---|---|---|
| `pair_dropout` (new switch, default 0) | g07, g09, g10 | 0 → 0.1 on the attention probabilities and inside the pair and node feed-forward networks of `PairBlock` | The pair blocks had no dropout at all, and the global `dropout` never reached them. The archived g09 runs kept lowering the training loss while validation AP stayed flat. |
| `lr` | g10 | 1e-4 → 3e-4 | g10 is g09 plus recycling, with the same width, depth and batch size, but had a 3× lower learning rate, which confounded the recycling comparison. |
| `dropout` | g01, g03 | 0 → 0.2 | They were the only models without dropout. |

With `pair_dropout` at 0, all ten models give bit-identical outputs and draw the same random
numbers as the first-round version. This was verified on CPU. With 0.1, evaluation outputs are
unchanged, because dropout is inactive at evaluation.

## 200-epoch round (2026-10-25, `outputs/pcba_200ep`)

This round runs after the 12-model screen, set up with `init --recipe long200` (`RECIPES` in
`src/screen_pcba.py`). It covers g09, g10 and g07 at seed 28 for 200 epochs, ranked by validation AP
in the screen, with no GIN run in this round. The settings are those of the screen, plus:

| Model | Change from the screen |
|---|---|
| g09 | dropout 0.1 → 0.2, pair_dropout 0.1 → 0.2 |
| g10 | dropout 0.1 → 0.2, pair_dropout 0.1 → 0.2 |
| g07 | pair_dropout 0.1 → 0.2 (its dropout is already 0.2) |

The reason is evidence of overfitting. Over the 100 screen epochs, smoothed validation AP for g09
was flat after epoch 80, and for g10 it fell after epoch 90. The archived 200-epoch g09 runs, from
before the review fixes, peaked at epochs 94–96. Their training loss kept falling (0.025 → 0.020)
while validation AP stayed flat. These dropout values are a judgement call and have not been tuned.

## Not changed (deliberately)

Everything else stays at the predeclared config A: the other learning rates and dropouts, weight decay, batch sizes, the loss and the size-bucketed batching. Further candidates from the reviews are separate follow-up experiments. These include g09 dropout 0.2, g07 learning rate 5e-4, g08 readout dropout, g06 weight decay 1e-4, EMA and FLAG.
