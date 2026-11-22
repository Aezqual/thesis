# Verification: peptides_struct

Code-cell hash 5282b04c32df298b. Report rebuilt from the run log `tests/output/logs/peptides_struct_final.log` (the report writer failed after all checks had run, because of a JSON serialisation error in the final debug-report dump; fixed). Every row below is the run's own output.

| Check | Device | Result | Time (s) | Summary |
|---|---|---|---|---|
| A1: self-tests kept from the molpcba debug cell (IO, LR schedule, EMA) | cpu | PASS | 0.1 | 7/7 self-tests |
| 1: data: split sizes, tasks, disjoint splits, node counts, labels / targets, feature dimensions | cpu | PASS | 0.0 | splits 10873/2331/2331, 11 tasks, nodes mean 150.9 max 444, NaN rate 0.000; targets on train: /mean/ <= 0.009, SD 0.997 to 1.011 (standardised: True; used as provided, not standardised again) |
| 2: loss with missing targets (BCE) and L1 loss against hand-computed values | cpu | PASS | 0.0 | BCE 0.70846 (hand 0.70846); L1 0.58333 (hand 0.58333); this dataset uses L1 |
| 3: metric equals the official implementation on 3 random inputs | cpu | PASS | 0.0 | MAE: max difference 5.6e-17 on 3 random inputs vs sklearn mean_absolute_error (GraphGPS CustomLogger.regression) and numpy mean /y - p/ |
| 4: checkpoint selection follows the metric's direction | cpu | PASS | 0.0 | curve [0.4, 0.31, 0.33, 0.31, 0.45, 0.45]: lowest at index 1, highest at index 4; this dataset: lower is better |
| 5: shortest-path buckets equal networkx on 20 random and 5 real graphs; bucket edges as specified | cpu | PASS | 0.2 | 16 buckets, ranges [(25, 32), (33, 48), (49, 64)] + far/disconnected; mismatches random 0/20, real 0/5 |
| 6: positional encoding: LapPE eigen-equation and sign flips in training only (Peptides) / RWSE against the official routine (molhiv) | cpu | PASS | 0.0 | max /Lv - lambda v/ 8.4e-08, norm error 1.6e-07, sign flips in training only (10/10 training calls differ from eval) |
| 7: parameter counts of both arms | cpu | PASS | 0.0 | GPS 504,539 (published 504,459, +80 = +0.016%), PairHGT 510,411 (+5,872, +1.16%) |
| 8: EMA decay from the real training loader | cpu | PASS | 0.0 | 85 steps/epoch, decay 0.995931; the molpcba value 0.9995 would give a half-life of 16.3 epochs here |
| A2: pair-channel unit tests kept from the molpcba debug cell (+ checkpointing equivalence) | cuda | PASS | 6.5 | 14/14 pair-channel tests; permutation 1.6e-14, batch independence 1.2e-14, checkpointing gradient difference 1.9e-16 |
| 9: test once: 0 test passes in a 2-epoch run on 256 graphs, exactly 2 in final_test (both arms) | cuda | PASS | 19.6 | GPS_ema: test loader iterated 2 times, all in final_test; PairHGT: test loader iterated 2 times, all in final_test |
| 10: save, restart and resume after a power cut 30 steps into an epoch gives bit-identical weights and history (both arms) | cuda | PASS | 48.4 | deterministic kernels, math attention kernel; GPS_ema: max weight difference 0.0e+00; PairHGT: max weight difference 0.0e+00 |
| 11: learning sanity: training loss on 256 graphs over 20 epochs (both arms) | cuda | FAIL, accepted exception (below) | 129.7 | GPS_ema: 0.5103 -> 0.3662 (28% lower); PairHGT: 0.4978 -> 0.3616 (27% lower) |
| 12: memory: one forward and backward pass of the worst batch (both arms), pair cell budget and checkpointing chosen from it | cuda | PASS | 18.3 | worst batch 128 graphs >= 385 nodes, 20.4 M pair cells; GPS peak 2.65 GiB; PairHGT choice: checkpointing True, budget 1,000,000 (adopted for this session) |
| 13: cost probe: 200 training steps and one validation pass (raw + EMA), seconds per epoch and hours per seed (both arms) | cuda | PASS | 349.0 | GPS_ema: 115 ms/step, 11 s/epoch, 0.62 h/seed; PairHGT: 1452 ms/step, 142 s/epoch, 7.87 h/seed; both arms x 5 seeds 42.5 h |
| A3: reporting cells | cuda | PASS | 46.9 | 11/11 reporting checks; molpcba EMA test from the summary {'n': 5, 'diff': 0.008150964945747474, 'lo': 0.003922202723215539, 'hi': 0.012379727168279408, 'in_favour': 5} |

## Accepted exceptions

* Check 11: FAIL. Decision: accepted as a documented exception by the user on 2026-11-22 (the rule and its 50% threshold are unchanged; the failure and the evidence are recorded).
  Evidence: tests/output/peptides_struct_check11_diagnostic.json: GPS_ema: training-mode loss before any update 0.693, after the 20 epochs 0.319 (-54%); epoch means 0.512 -> 0.369 (-28%, the quantity of check 11); eval-mode loss 8.38 -> 0.446; PairHGT: training-mode loss before any update 0.692, after the 20 epochs 0.318 (-54%); epoch means 0.503 -> 0.366 (-27%, the quantity of check 11); eval-mode loss 8.40 -> 0.382. Both arms behave alike; the L1 loss and the MAE metric pass checks 2 and 3. Most of the drop happens inside epoch 1 (standardised targets), so the epoch-mean comparison of check 11 understates the learning.
  The decision and the evidence are also recorded in prereg.json of both arms (key 'verification').

prereg.json of both arms: GPS_ema config hash ec7c1c1b6f8fd449, exec settings {'pair_cell_budget': 1000000, 'pair_checkpoint': True, 'num_workers': 2, 'gpu_mem_fraction': 0.92}, PairHGT config hash 74ab09727852a3b6, exec settings {'pair_cell_budget': 1000000, 'pair_checkpoint': True, 'num_workers': 2, 'gpu_mem_fraction': 0.92}.
