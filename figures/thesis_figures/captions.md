# Caption drafts

Figures and tables of the PairHGT confirmatory runs on ogbg-molpcba (4 arms, 5 seeds each). Written by `scripts/make_figures.py`; every number comes from data/ and tables/. Figure files: report/ (thesis), slides/ (defense), appendix/.

## F0. Architecture of PairHGT

Architecture of PairHGT, drawn from the model code of the confirmatory notebook and the frozen configuration in prereg.json. (a) Input encoders and readout. Atoms: the OGB AtomEncoder (364 dimensions) concatenated with a linear encoding (20 dimensions) of the batch-normalised return probabilities of random walks of 1 to 16 steps (RWSE). Bonds: the OGB BondEncoder (384). Atom pairs: every pair (i, j) of a molecule gets an embedding (16 dimensions) of its shortest-path distance (0 to 7 bonds, or more than 7 or not connected: 9 buckets), plus a 16-dimensional bond embedding if i and j are bonded. After 5 layers the atom vectors are averaged and a linear layer gives the 128 task logits (sigmoid; binary cross-entropy over the labelled entries). (b) One layer. Gray: the GPS layer of the baseline, with a local GatedGCN branch on the bonds and a global multi-head attention branch over all atoms (4 heads of width d_h = 96), each followed by batch normalisation (BN), and a feed-forward network (FFN) on their sum. Blue: the pair channel, which GPS + EMA does not have. It adds the pair bias b_ij = W_b LN(p_ij) to the attention score of each head before the softmax, and multiplies each attention weight alpha_ij, after the softmax and the attention dropout, by the value gate gamma_ij = sigmoid(W_g LN(p_ij)), which starts at sigmoid(2) = 0.88 and is not renormalised. The scores s_ij of the 4 heads are written back into the pair vector (W_s), followed by a pair feed-forward network (FFN_p); both steps are residual with dropout 0.1, and padded cells stay 0. Markers as in the result figures: the arm Gate only (green diamond) has no pair bias; the arm Gate fixed at 1 (orange triangle) has no value gate. Dropout 0.2 on the node path and 0.5 on the attention weights; LN: layer normalisation. Parameters: 9,744,860 (GPS + EMA), 9,751,972 (PairHGT) and 9,751,632 (each ablation); the counts implied by the drawn dimensions equal these (architecture/verification.md).

## F1. Validation curves

Validation AP per epoch for GPS + EMA and PairHGT, (a) raw weights and (b) EMA weights. Lines: mean over the 5 seeds; shaded band in the colour of the arm: minimum to maximum over the 5 seeds. Markers: the epoch selected for each seed on its own validation curve (hollow: raw, filled: EMA). The y axis starts at 0.20; the first 9 epochs lie partly below it. Validation AP is the macro AP over the 128 tasks.

## F2. Paired differences

Paired differences between PairHGT and each comparator over the 5 seeds: (a) raw validation AP, (b) raw test AP, (c) EMA test AP. Each row compares PairHGT with the arm named on the left (PairHGT minus that arm; positive favours PairHGT). Hollow markers: the 5 per-seed differences; filled marker: their mean; bar: 95% t-interval (df 4). The vertical line marks 0. Against GPS + EMA the mean differences are +0.0011 (raw validation, 95% t-interval -0.0006 to +0.0028), +0.0059 (raw test, +0.0021 to +0.0097) and +0.0082 (EMA test, +0.0039 to +0.0124). Test AP is the macro AP over the 127 test tasks with both classes; validation AP uses all 128 tasks.

## F3. Ablation: test AP of the four arms

Test AP of the four arms, (a) raw weights and (b) EMA weights, each at the checkpoint selected on its own validation curve. Thin gray lines: one seed each, linking the same seed across arms. Markers: mean over the 5 seeds (hollow: raw, filled: EMA); bars: 95% t-interval over the 5 seeds (df 4). Test AP is the macro AP over the 127 test tasks with both classes. The y axis does not start at 0.

## F4. Training dynamics

Training dynamics of GPS + EMA and PairHGT: (a) training loss, (b) validation loss (masked binary cross-entropy over the labelled entries, raw weights), (c) learning rate. Lines: mean over the 5 seeds; shaded band in the colour of the arm: minimum to maximum over the 5 seeds. The loss axes are cut to the range of epochs 3 to 100: epochs 1, 2 of the training loss (mean 0.698 and 0.337 for GPS + EMA) and epochs 1, 2 of the validation loss lie above it. The learning rate (one value per epoch) is the same in all 20 runs: linear warm-up from 5e-10 in epoch 1 to 0.0005 in epoch 6, then cosine decay to 1.4e-07 in epoch 100.

## F5. Effect of the weight average (EMA)

Effect of the weight average (EMA, decay 0.9995). (a) EMA minus raw validation AP per epoch, mean over the 5 seeds, for the four arms. (b) EMA minus raw test AP for each seed (hollow markers, each at the checkpoint selected on its own validation curve) and the mean over the 5 seeds (horizontal line): GPS + EMA +0.0075, gate only +0.0083, gate fixed at 1 +0.0072, PairHGT +0.0098. The horizontal line at 0 marks no difference.

## F6. Ranking quality (exploratory)

Exploratory analysis. Ranking quality on the test set, EMA weights, GPS + EMA and PairHGT: (a) ROC curve and (b) precision-recall curve over all labelled (molecule, task) entries pooled (micro); (c) ROC curve and (d) precision-recall curve averaged over the 127 test tasks with both classes (macro). Each seed's curve is evaluated on a common grid of 501 points (precision interpolated as the highest precision at equal or higher recall); lines: mean over the 5 seeds; shaded band in the colour of the arm: minimum to maximum over the 5 seeds. Legends: mean over the 5 seeds of ROC-AUC or AP; the macro AP is the official metric (mean of the per-task AP). Horizontal line in (b): fraction of positives among the labelled entries (0.0168); in (d): mean positive rate of the tasks. The diagonal in (a) and (c) is a random ranking.

## F7. Calibration (exploratory)

Exploratory analysis. Calibration on the test set, EMA weights, GPS + EMA and PairHGT; each labelled (molecule, task) entry is one binary prediction (sigmoid of the saved logit). (a) Reliability diagram on log axes: 15 equal-count bins of the predictions pooled over the 5 seeds; markers: mean predicted probability and observed fraction of positives per bin; vertical bars: minimum to maximum over the 5 seeds of the observed fraction in the same bins; the diagonal is perfect calibration. (b, c) Distribution of the predicted probability for true negatives and true positives, 50 equal-width bins, pooled over the 5 seeds, as a fraction of the entries of that class (log axis; empty bins are not drawn). The two arms differ by at most 8% in any bin of (b) and (c), so their lines lie on top of each other at this scale (both are in data/F7_calibration.csv). Mean over the 5 seeds (sample SD): expected calibration error with 15 equal-width bins 0.0049 (SD 0.0003) for GPS + EMA and 0.0048 (SD 0.0002) for PairHGT; with 15 equal-count bins 0.0045 (SD 0.0002) and 0.0044 (SD 0.0002); Brier score 0.01132 (SD 0.00004) and 0.01119 (SD 0.00005).

## F8. Per-task gain (exploratory)

Exploratory analysis. Per-task difference in test AP, PairHGT minus GPS + EMA, EMA weights, for the 127 test tasks with both classes (task PCBA-493208 has only one class in the test split). (a) Tasks sorted by the mean difference over the 5 seeds (markers); vertical lines: minimum to maximum of the 5 per-seed differences. 98 tasks lie above 0 and 29 below; the mean over tasks is +0.0082, which equals the macro difference. (b) The same mean difference against the fraction of positives of the task in the test split (log axis); Spearman rank correlation 0.05 (p = 0.55, descriptive). The horizontal line marks 0.

## F9. Pair channel of PairHGT (exploratory)

Exploratory analysis. Pair channel of PairHGT, EMA weights, validation molecules only. (a) Mean value gate sigmoid(W_g LN(p_ij)), which multiplies the attention weight of atom pair (i, j) after the softmax (it is not renormalised). (b) Mean attention bias W_b LN(p_ij), added to the attention score before the softmax; because the softmax of each query atom ignores a constant shift, only differences between the columns of a row matter, not the absolute level. Rows: layers 1 to 5; columns: shortest-path distance in bonds (0 is the atom with itself; >7 includes pairs in different fragments of the same molecule). Each cell: mean over all valid atom pairs, the 4 heads and the 5 seeds (gate with 2 decimals, bias with 1); padded atoms are excluded. The seed-to-seed SD is up to 0.24 for the gate and 1.69 for the bias (appendix F9c and data/F9_pair_channel.csv); per-head maps are in appendix F9b. The rebuilt models reproduce the recorded validation AP of each seed within 0.0000044 (verification check 5).

## F9b. Pair channel per head (appendix)

Appendix to F9, exploratory analysis: the same maps per attention head (rows: heads 1 to 4; left column: mean value gate, 2 decimals; right column: mean attention bias, 1 decimal, full precision in data/F9_pair_channel.csv; one colour scale per column), mean over the 5 seeds, EMA weights, validation molecules only.

## F9c. Seed-to-seed SD of the pair channel (appendix)

Appendix to F9, exploratory analysis: sample SD over the 5 seeds of the head-averaged maps of F9, (a) value gate and (b) attention bias.

## F10. Cost

Cost. (a) Test AP against the number of parameters. Left, log axis: gray crosses, published results with 10 seeds and no external data, as given in the task (GraphGPS, Rampasek et al., NeurIPS 2022, with its SD; the others from the OGB leaderboard, checked 1 Nov 2026), not re-run here; the gray band marks 9.74 to 9.75 million parameters, the size of all four arms of this study. Right, same y axis: the four arms of this study, which all have that size, mean over 5 seeds with bars of plus and minus one sample SD (hollow: raw weights, filled: EMA weights). The comparison is descriptive: different seed counts and training setups, no ranking or parity claim. (b) Minutes per epoch on the RTX A4000 (dark part of the bar: training; light part: validation of the raw and the EMA weights; bars in the colour of the arm), the median over the 100 epochs of each run, then the mean over the 5 seeds; error bars on the total: minimum to maximum over the 5 seeds; the number is the mean total.

## F11. Seeds needed (planning)

Planning. Smallest true mean difference that a two-sided paired t-test (alpha 0.05, df n minus 1) detects with 80% power, against the number of paired seeds n, for PairHGT minus GPS + EMA. Each curve uses the observed sample SD of the 5 paired differences of that metric (in the legend), taken as the true SD. Thin horizontal lines: the observed mean differences (+0.0011, +0.0059 and +0.0082). With 5 seeds the detectable difference is 0.0023 (raw validation), 0.0052 (raw test) and 0.0057 (EMA test). The vertical line marks the 5 seeds of this study. The power is computed with the noncentral t distribution.

## F12. Validation curves per seed (appendix)

Appendix. Validation AP per epoch for each seed separately (panels a to e: seeds 101, 202, 323, 432, 543) and all four arms; F12a raw weights, F12b EMA weights. Markers: the epoch selected on that run's own validation curve (hollow: raw, filled: EMA). Same axes in every panel; the y axis starts at 0.16, so the first epochs lie below it, and so does this later stretch: gate fixed at 1, seed 101, EMA weights, epochs 18 to 20 (lowest 0.1141).

## T1. Per-seed results

Per-seed results of the four arms on ogbg-molpcba. Epochs are 1-based and selected on each weight type's own validation curve (best validation AP, first epoch on ties). Validation AP: macro over 128 tasks; test AP: macro over the 127 test tasks with both classes, evaluated once per weight type after training.

## T2. Mean and SD per arm

Mean and sample SD (ddof 1) over the 5 seeds of each arm. AP definitions and checkpoint selection as in Table T1.

## T3. Paired differences

Paired differences over the 5 seeds (PairHGT minus the named arm; positive favours PairHGT). SD: sample SD (ddof 1) of the differences; 95% t-interval and p: paired t-test, df 4, two-sided; last column: number of seeds with a positive difference.

## T4. Ablation rule

Pre-registered ablation rule: a component is kept only if PairHGT leads the ablation by at least the margin in validation AP on both raw and EMA weights (mean over the 5 matched seeds). Leads are PairHGT minus the ablation. Test results do not enter the rule.

## T5. Cost

Cost per arm. Seconds per epoch: median over the 100 epochs of each run, mean over the 5 seeds; validation time covers one pass with the raw and one with the EMA weights (43,793 molecules each). Hours per seed: sum of all 100 epoch times. Time ratio: training plus validation seconds per epoch relative to GPS + EMA, computed only because every run used the same GPU model. Every run and every timing used one NVIDIA RTX A4000. Inference (measured after the runs with scripts/measure_inference.py, seed 101 raw weights, validation split only, TF32 as in training): model forward time for one pass over the 43,793 validation molecules in batches of 512 with the batches already on the GPU, and the median latency for one molecule at a time. All runs had the GPU to themselves (one GPU job at a time); other operating conditions that can change epoch times (power limit, a concurrent CPU job during the first runs, one cooler pause) are listed in environment/environment.md, and the medians limit their effect.

## T6. Per-task metrics

Per-task test metrics (CSV only): labelled molecules and positive rate per task in the test split, AP of every arm and weight type (mean and sample SD over the 5 seeds), ROC-AUC of the two main arms with EMA weights, and the per-task gain of F8 (PairHGT minus GPS + EMA, EMA weights). Exploratory analysis.

## Notes for the text

* Ablation rule (T4): PairHGT leads gate fixed at 1 by +0.0015 (raw) and +0.0032 (EMA) validation AP, and gate only by +0.0028 (raw) and +0.0019 (EMA). The margin is 0.002, so the pre-registered rule is not met for either component. PairHGT is ahead of both ablations on test AP, but the rule is defined on validation AP, and the test results must not be used to overturn it.
* Test AP is the macro AP over 127 tasks: one task has only one class in the test split, and the official OGB rule leaves it out. Validation AP uses all 128 tasks.
* The paired intervals in this thesis use the full-precision per-seed values (verification.md, check 3).

* One run had a training instability: PairHGT, gate fixed at 1, seed 101. From epoch 18 on, the largest gradient norm of an epoch (before clipping at 1.0) exceeded 5 in 65 of the remaining 83 epochs, with a maximum of 236; between the warm-up and epoch 17 it was at most 1.6. Its EMA validation AP fell from 0.263 (epoch 16) to 0.114 (epoch 18) and recovered over the following epochs; no step was skipped (no non-finite loss or gradient). Its raw checkpoint was selected at epoch 91 (the other 19 runs: epochs 36 to 62). No other run has more than 2 epochs with a gradient norm above 5 after the warm-up. Under the pre-registered protocol the seed is kept. Exploratory, for information only: without this seed, PairHGT's validation lead over gate fixed at 1 would be -0.0002 (raw) and +0.0000 (EMA) instead of +0.0015 and +0.0032; the outcome of the ablation rule would be the same. One unstable seed out of five is not evidence about the value gate.
