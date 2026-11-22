# Verification: peptides-func

Run 2026-11-22 13:02:22 on NVIDIA RTX A4000 (torch 2.11.0+cu128). Wall time of this test run: 0.9 min (including loading the cached data). Checks A1 to 13 come from the earlier complete run (code-cell hash 09d39b6d8bc2f3b9); A3 and the prereg files were rerun with the current code (hash 5282b04c32df298b). The two hashes differ only in the reporting cell (the NaN-safe power bisection), which checks A1 to 13 do not use. The 0.9 min is the wall time of that rerun; the check times below add up to 10.3 min.

| Check | Device | Result | Time (s) | Summary |
|---|---|---|---|---|
| A1: self-tests kept from the molpcba debug cell (IO, LR schedule, EMA) | cpu | PASS | 0.1 | 7/7 self-tests |
| 1: data: split sizes, tasks, disjoint splits, node counts, labels / targets, feature dimensions | cpu | PASS | 0.0 | splits 10873/2331/2331, 10 tasks, nodes mean 150.9 max 444, NaN rate 0.000; positive rate per task (train) [0.0888, 0.0354, 0.0642, 0.0623, 0.6272, 0.1976, 0.1069, 0.1841, 0.02, 0.2598] |
| 2: loss with missing targets (BCE) and L1 loss against hand-computed values | cpu | PASS | 0.0 | BCE 0.70846 (hand 0.70846); L1 0.58333 (hand 0.58333); this dataset uses BCE |
| 3: metric equals the official implementation on 3 random inputs | cpu | PASS | 0.1 | AP: max difference 0.0e+00 on 3 random inputs vs GraphGPS metrics_ogb.eval_ap (verbatim copy) and OGB Evaluator._eval_ap |
| 4: checkpoint selection follows the metric's direction | cpu | PASS | 0.0 | curve [0.4, 0.31, 0.33, 0.31, 0.45, 0.45]: lowest at index 1, highest at index 4; this dataset: higher is better |
| 5: shortest-path buckets equal networkx on 20 random and 5 real graphs; bucket edges as specified | cpu | PASS | 0.2 | 16 buckets, ranges [(25, 32), (33, 48), (49, 64)] + far/disconnected; mismatches random 0/20, real 0/5 |
| 6: positional encoding: LapPE eigen-equation and sign flips in training only (Peptides) / RWSE against the official routine (molhiv) | cpu | PASS | 0.0 | max /Lv - lambda v/ 8.4e-08, norm error 1.6e-07, sign flips in training only (10/10 training calls differ from eval) |
| 7: parameter counts of both arms | cpu | PASS | 0.0 | GPS 504,442 (published 504,362, +80 = +0.016%), PairHGT 510,314 (+5,872, +1.16%) |
| 8: EMA decay from the real training loader | cpu | PASS | 0.0 | 85 steps/epoch, decay 0.995931; the molpcba value 0.9995 would give a half-life of 16.3 epochs here |
| A2: pair-channel unit tests kept from the molpcba debug cell (+ checkpointing equivalence) | cuda | PASS | 6.3 | 14/14 pair-channel tests; permutation 1.6e-14, batch independence 1.4e-14, checkpointing gradient difference 1.1e-16 |
| 9: test once: 0 test passes in a 2-epoch run on 256 graphs, exactly 2 in final_test (both arms) | cuda | PASS | 17.3 | GPS_ema: test loader iterated 2 times, all in final_test; PairHGT: test loader iterated 2 times, all in final_test |
| 10: save, restart and resume after a power cut 30 steps into an epoch gives bit-identical weights and history (both arms) | cuda | PASS | 44.6 | deterministic kernels, math attention kernel; GPS_ema: max weight difference 0.0e+00; PairHGT: max weight difference 0.0e+00 |
| 11: learning sanity: training loss on 256 graphs over 20 epochs (both arms) | cuda | PASS | 123.9 | GPS_ema: 0.6404 -> 0.2506 (61% lower); PairHGT: 0.6339 -> 0.2558 (60% lower) |
| 12: memory: one forward and backward pass of the worst batch (both arms), pair cell budget and checkpointing chosen from it | cuda | PASS | 18.4 | worst batch 128 graphs >= 385 nodes, 20.4 M pair cells; GPS peak 2.65 GiB; PairHGT choice: checkpointing True, budget 2,000,000 (adopted for this session) |
| 13: cost probe: 200 training steps and one validation pass (raw + EMA), seconds per epoch and hours per seed (both arms) | cuda | PASS | 404.3 | GPS_ema: 114 ms/step, 11 s/epoch, 0.61 h/seed; PairHGT: 1700 ms/step, 166 s/epoch, 9.24 h/seed; both arms x 5 seeds 49.3 h |
| A3: reporting, paired-comparison, cross-dataset and analysis cells on tiny finished runs (temporary folder) | cuda | PASS | 50.7 | 11/11 reporting checks; molpcba EMA test from the summary {'n': 5, 'diff': 0.008150964945747474, 'lo': 0.003922202723215539, 'hi': 0.012379727168279408, 'in_favour': 5} |
