# Verification: ogbg-molhiv

Run 2026-11-22 13:19:28 on NVIDIA RTX A4000 (torch 2.11.0+cu128). Wall time of this test run: 4.3 min (including loading the cached data).

| Check | Device | Result | Time (s) | Summary |
|---|---|---|---|---|
| A1: self-tests kept from the molpcba debug cell (IO, LR schedule, EMA) | cpu | PASS | 0.1 | 7/7 self-tests |
| 1: data: split sizes, tasks, disjoint splits, node counts, labels / targets, feature dimensions | cpu | PASS | 0.0 | splits 32901/4113/4113, 1 tasks, nodes mean 25.5 max 222, NaN rate 0.000; positive rate per task (train) [0.0374] |
| 2: loss with missing targets (BCE) and L1 loss against hand-computed values | cpu | PASS | 0.0 | BCE 0.70846 (hand 0.70846); L1 0.58333 (hand 0.58333); this dataset uses BCE |
| 3: metric equals the official implementation on 3 random inputs | cpu | PASS | 0.0 | ROC-AUC: max difference 0.0e+00 on 3 random inputs vs OGB Evaluator('ogbg-molhiv') and sklearn roc_auc_score |
| 4: checkpoint selection follows the metric's direction | cpu | PASS | 0.0 | curve [0.4, 0.31, 0.33, 0.31, 0.45, 0.45]: lowest at index 1, highest at index 4; this dataset: higher is better |
| 5: shortest-path buckets equal networkx on 20 random and 5 real graphs; bucket edges as specified | cpu | PASS | 0.0 | 9 buckets, ranges [(5, 5), (6, 6), (7, 7)] + far/disconnected; mismatches random 0/20, real 0/5 |
| 6: positional encoding: LapPE eigen-equation and sign flips in training only (Peptides) / RWSE against the official routine (molhiv) | cpu | PASS | 0.0 | RWSE max difference 1.5e-08 (this dataset uses RWSE, no LapPE) |
| 7: parameter counts of both arms | cpu | PASS | 0.0 | GPS 558,673 (published 558,625, +48 = +0.009%), PairHGT 572,545 (+13,872, +2.48%) |
| 8: EMA decay from the real training loader | cpu | PASS | 0.0 | 1029 steps/epoch, decay 0.999663; the molpcba value 0.9995 would give a half-life of 1.3 epochs here |
| A2: pair-channel unit tests kept from the molpcba debug cell (+ checkpointing equivalence) | cuda | PASS | 2.3 | 14/14 pair-channel tests; permutation 4.5e-11, batch independence 9.4e-11, checkpointing gradient difference 1.3e-16 |
| 9: test once: 0 test passes in a 2-epoch run on 256 graphs, exactly 2 in final_test (both arms) | cuda | PASS | 10.1 | GPS_ema: test loader iterated 2 times, all in final_test; PairHGT: test loader iterated 2 times, all in final_test |
| 10: save, restart and resume after a power cut 30 steps into an epoch gives bit-identical weights and history (both arms) | cuda | PASS | 32.9 | deterministic kernels, math attention kernel; GPS_ema: max weight difference 0.0e+00; PairHGT: max weight difference 0.0e+00 |
| 11: learning sanity: training loss on 256 graphs over 20 epochs (both arms) | cuda | PASS | 68.7 | GPS_ema: 0.4532 -> 0.1079 (76% lower); PairHGT: 0.4396 -> 0.1144 (74% lower) |
| 12: memory: one forward and backward pass of the worst batch (both arms), pair cell budget and checkpointing chosen from it | cuda | PASS | 4.1 | worst batch 32 graphs >= 138 nodes, 0.9 M pair cells; GPS peak 0.58 GiB; PairHGT choice: checkpointing False, budget 1,000,000 |
| 13: cost probe: 200 training steps and one validation pass (raw + EMA), seconds per epoch and hours per seed (both arms) | cuda | PASS | 46.5 | GPS_ema: 44 ms/step, 50 s/epoch, 1.40 h/seed; PairHGT: 98 ms/step, 112 s/epoch, 3.11 h/seed; both arms x 5 seeds 22.5 h |
| 13b: two molhiv runs on the GPU at the same time (100 steps each, both arms) | cuda | PASS | 58.4 | GPS_ema: alone 43 ms/step, two at once 53, 53 ms/step, fits True, the pair finishes 1.63x faster than two runs in a row; PairHGT: alone 95 ms/step, two at once 182, 180 ms/step, fits True, the pair finishes 1.05x faster than two runs in a row |
| A3: reporting, paired-comparison, cross-dataset and analysis cells on tiny finished runs (temporary folder) | cuda | PASS | 30.4 | 11/11 reporting checks; molpcba EMA test from the summary {'n': 5, 'diff': 0.008150964945747474, 'lo': 0.003922202723215539, 'hi': 0.012379727168279408, 'in_favour': 5} |
