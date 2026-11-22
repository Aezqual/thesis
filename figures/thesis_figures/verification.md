# Verification of the PairHGT confirmatory runs (ogbg-molpcba)

Written 2026-11-19 16:45 by `scripts/verify.py`. Overall: **PASS** (431 of 431 checks passed; 2 of them accepted because they differ from the task table only through rounding, see below).

## Inventory

Base folder: `<home>/thesis/outputs/pairhgt`

Run folders under `checkpoints/`: 4 (gps_conf_A_gateonly_nobias_ep100_molpcba, gps_conf_A_nogate_notrip_ep100_molpcba, gps_conf_GPS_ema_ep100_molpcba, gps_conf_PairHGT_ep100_molpcba). Exploratory folders (`gps_tune_*`): none on this machine.

| Run folder | Epochs | Raw: epoch / val AP / test AP | EMA: epoch / val AP / test AP | Test passes | GPU recorded | npz arrays (graphs x tasks) | Files |
|---|---|---|---|---|---|---|---|
| gps_conf_A_gateonly_nobias_ep100_molpcba/seed101 | 100 | 42 / 0.2979 / 0.2927 | 37 / 0.3064 / 0.3014 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_gateonly_nobias_ep100_molpcba/seed202 | 100 | 46 / 0.3018 / 0.2914 | 44 / 0.3087 / 0.3002 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_gateonly_nobias_ep100_molpcba/seed323 | 100 | 37 / 0.2991 / 0.2917 | 44 / 0.3073 / 0.2999 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_gateonly_nobias_ep100_molpcba/seed432 | 100 | 50 / 0.3032 / 0.2943 | 38 / 0.3097 / 0.3030 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_gateonly_nobias_ep100_molpcba/seed543 | 100 | 36 / 0.3011 / 0.2921 | 37 / 0.3084 / 0.2992 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_nogate_notrip_ep100_molpcba/seed101 | 100 | 91 / 0.2973 / 0.2909 | 92 / 0.2970 / 0.2916 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_nogate_notrip_ep100_molpcba/seed202 | 100 | 49 / 0.3003 / 0.2936 | 41 / 0.3078 / 0.3026 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_nogate_notrip_ep100_molpcba/seed323 | 100 | 39 / 0.3064 / 0.2938 | 48 / 0.3117 / 0.3043 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_nogate_notrip_ep100_molpcba/seed432 | 100 | 55 / 0.3036 / 0.2968 | 45 / 0.3100 / 0.3072 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_A_nogate_notrip_ep100_molpcba/seed543 | 100 | 56 / 0.3020 / 0.2907 | 53 / 0.3073 / 0.2963 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_GPS_ema_ep100_molpcba/seed101 | 100 | 56 / 0.3044 / 0.2900 | 50 / 0.3103 / 0.2995 | 2 | NVIDIA RTX A4000 (0 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.3 MB), best.pt (37.3 MB), best_ema.prev (37.3 MB), best_ema.pt (37.3 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.1 MB), last.pt (149.1 MB), progress.json (0.0 MB) |
| gps_conf_GPS_ema_ep100_molpcba/seed202 | 100 | 51 / 0.3020 / 0.2897 | 46 / 0.3085 / 0.2947 | 2 | NVIDIA RTX A4000 (0 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.3 MB), best.pt (37.3 MB), best_ema.prev (37.3 MB), best_ema.pt (37.3 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.1 MB), last.pt (149.1 MB), progress.json (0.0 MB) |
| gps_conf_GPS_ema_ep100_molpcba/seed323 | 100 | 53 / 0.2984 / 0.2948 | 37 / 0.3043 / 0.2994 | 2 | NVIDIA RTX A4000 (0 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.3 MB), best.pt (37.3 MB), best_ema.prev (37.3 MB), best_ema.pt (37.3 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.1 MB), last.pt (149.1 MB), progress.json (0.0 MB) |
| gps_conf_GPS_ema_ep100_molpcba/seed432 | 100 | 51 / 0.3028 / 0.2916 | 50 / 0.3083 / 0.2998 | 2 | NVIDIA RTX A4000 (0 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.3 MB), best.pt (37.3 MB), best_ema.prev (37.3 MB), best_ema.pt (37.3 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.1 MB), last.pt (149.1 MB), progress.json (0.0 MB) |
| gps_conf_GPS_ema_ep100_molpcba/seed543 | 100 | 51 / 0.3040 / 0.2861 | 48 / 0.3098 / 0.2964 | 2 | NVIDIA RTX A4000 (0 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.3 MB), best.pt (37.3 MB), best_ema.prev (37.3 MB), best_ema.pt (37.3 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.1 MB), last.pt (149.1 MB), progress.json (0.0 MB) |
| gps_conf_PairHGT_ep100_molpcba/seed101 | 100 | 39 / 0.3056 / 0.2943 | 40 / 0.3131 / 0.3043 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_PairHGT_ep100_molpcba/seed202 | 100 | 62 / 0.3036 / 0.2963 | 48 / 0.3097 / 0.3062 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_PairHGT_ep100_molpcba/seed323 | 100 | 50 / 0.3005 / 0.2967 | 45 / 0.3065 / 0.3050 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_PairHGT_ep100_molpcba/seed432 | 100 | 48 / 0.3045 / 0.2982 | 41 / 0.3118 / 0.3119 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |
| gps_conf_PairHGT_ep100_molpcba/seed543 | 100 | 39 / 0.3028 / 0.2962 | 35 / 0.3090 / 0.3033 | 2 | NVIDIA RTX A4000 (1 resume(s)) | best: val 43793x128, test 43793x128; best_ema: val 43793x128, test 43793x128 | best.prev (37.4 MB), best.pt (37.4 MB), best_ema.prev (37.4 MB), best_ema.pt (37.4 MB), best_ema_preds.npz (86.2 MB), best_preds.npz (86.2 MB), last.prev (149.3 MB), last.pt (149.3 MB), progress.json (0.0 MB) |

Keys of `progress.json` (identical in every run): `seed`, `epochs_done`, `max_epoch`, `params`, `protocol`, `notebook_version`, `arm`, `config_hash`, `report_name`, `legacy_arm_name`, `history`, `best`, `best_ema`, `final`, `ema_decay`, `status`, `finished`, `pair`, `identity`, `env`, `resumes`, `exec_settings`, `updated`

Keys of `history`: `lr`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_ap`, `test_loss`, `test_acc`, `test_ap`, `seconds`, `train_seconds`, `eval_seconds`, `max_temp_c`, `oom_skipped`, `nonfinite_skipped`, `grad_norm_mean`, `grad_norm_max`, `ema_val_ap`, `ema_test_ap`

## Summary

| Check | What | Passed | Failed |
|---|---|---|---|
| 0 | Runs present | 1 | 0 |
| 1 | Selected epoch = argmax of own validation curve | 40 | 0 |
| 2 | AP recomputed from saved logits (OGB Evaluator) | 80 | 0 |
| 3 | Values match the run table and the paired result | 83 | 0 |
| 4 | npz epoch and checkpoint SHA | 120 | 0 |
| 5 | Rebuilt EMA model reproduces validation AP (F9) | 5 | 0 |
| A | Protocol, skips, config hash, parameters (additional) | 100 | 0 |
| B | Same molecules and labels in every run (additional) | 2 | 0 |

## Items accepted after review

The paired table in the task was computed from the per-seed values rounded to 4 decimals. Recomputed from those rounded values, it is reproduced exactly; from the full-precision values two interval ends move by 1 in the 4th decimal. The thesis uses the full-precision values (approved by the user on 2026-11-19).

| Run | What | Both versions | Note |
|---|---|---|---|
| PairHGT minus GPS + EMA | raw_val: mean and 95% t-interval (df 4) | full precision +0.00111 [-0.00056, +0.00278], i.e. +0.0011 [-0.0006, +0.0028]; task table +0.0011 [-0.0006, +0.0027]; from the 4-decimal per-seed inputs +0.00108 [-0.00055, +0.00271] | differs from the task table only through rounding of the inputs (reproduced exactly from the rounded values); full precision used, approved by the user on 2026-11-19 |
| PairHGT minus GPS + EMA | ema_test: mean and 95% t-interval (df 4) | full precision +0.00815 [+0.00392, +0.01238], i.e. +0.0082 [+0.0039, +0.0124]; task table +0.0082 [+0.0040, +0.0124]; from the 4-decimal per-seed inputs +0.00818 [+0.00396, +0.01240] | differs from the task table only through rounding of the inputs (reproduced exactly from the rounded values); full precision used, approved by the user on 2026-11-19 |

## All checks

| Check | Run | What | Value | Tolerance | Result |
|---|---|---|---|---|---|
| 0 | all | 4 arms x 5 seeds present | 20 of 20 |  | pass |
| 1 | GPS + EMA, seed 101 | raw: selected epoch = first argmax of the val_ap curve | final 55 (1-based 56), argmax 55, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 101 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.289986 vs 0.289986 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 101 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.304357 vs 0.304355 (diff 1.7e-06) | 0.0001 | pass |
| 4 | GPS + EMA, seed 101 | raw: npz epoch = selected epoch | 55 vs 55 | exact | pass |
| 4 | GPS + EMA, seed 101 | raw: SHA-256 (16 hex) of best.pt = final | 59c0d5da5f4208da vs 59c0d5da5f4208da | exact | pass |
| 4 | GPS + EMA, seed 101 | raw: epoch stored in best.pt = selected epoch | 55 vs 55 | exact | pass |
| 1 | GPS + EMA, seed 101 | ema: selected epoch = first argmax of the ema_val_ap curve | final 49 (1-based 50), argmax 49, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 101 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.299489 vs 0.299489 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 101 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.310345 vs 0.310345 (diff 5.9e-07) | 0.0001 | pass |
| 4 | GPS + EMA, seed 101 | ema: npz epoch = selected epoch | 49 vs 49 | exact | pass |
| 4 | GPS + EMA, seed 101 | ema: SHA-256 (16 hex) of best_ema.pt = final | 2d6962cee2129574 vs 2d6962cee2129574 | exact | pass |
| 4 | GPS + EMA, seed 101 | ema: epoch stored in best_ema.pt = selected epoch | 49 vs 49 | exact | pass |
| 3 | GPS + EMA, seed 101 | raw_val vs run table | 0.304355 vs 0.3044 | 5e-5 | pass |
| 3 | GPS + EMA, seed 101 | raw_test vs run table | 0.289986 vs 0.2900 | 5e-5 | pass |
| 3 | GPS + EMA, seed 101 | ema_test vs run table | 0.299489 vs 0.2995 | 5e-5 | pass |
| 3 | GPS + EMA, seed 101 | best raw epoch (1-based) vs run table | 56 vs 56 | exact | pass |
| A | GPS + EMA, seed 101 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | GPS + EMA, seed 101 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | GPS + EMA, seed 101 | config hash = prereg.json; seeds = prereg.json | 03eeeb0655c2d504 vs 03eeeb0655c2d504; [101, 202, 323, 432, 543] | exact | pass |
| A | GPS + EMA, seed 101 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | GPS + EMA, seed 101 | parameter count | 9,744,860 vs 9,744,860 | exact | pass |
| 1 | GPS + EMA, seed 202 | raw: selected epoch = first argmax of the val_ap curve | final 50 (1-based 51), argmax 50, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 202 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.289661 vs 0.289661 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 202 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.301954 vs 0.301955 (diff 6.2e-07) | 0.0001 | pass |
| 4 | GPS + EMA, seed 202 | raw: npz epoch = selected epoch | 50 vs 50 | exact | pass |
| 4 | GPS + EMA, seed 202 | raw: SHA-256 (16 hex) of best.pt = final | 82956877acf3bfc7 vs 82956877acf3bfc7 | exact | pass |
| 4 | GPS + EMA, seed 202 | raw: epoch stored in best.pt = selected epoch | 50 vs 50 | exact | pass |
| 1 | GPS + EMA, seed 202 | ema: selected epoch = first argmax of the ema_val_ap curve | final 45 (1-based 46), argmax 45, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 202 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.294653 vs 0.294653 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 202 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.308451 vs 0.308453 (diff 1.9e-06) | 0.0001 | pass |
| 4 | GPS + EMA, seed 202 | ema: npz epoch = selected epoch | 45 vs 45 | exact | pass |
| 4 | GPS + EMA, seed 202 | ema: SHA-256 (16 hex) of best_ema.pt = final | 0c34ff6f85cfe5f8 vs 0c34ff6f85cfe5f8 | exact | pass |
| 4 | GPS + EMA, seed 202 | ema: epoch stored in best_ema.pt = selected epoch | 45 vs 45 | exact | pass |
| 3 | GPS + EMA, seed 202 | raw_val vs run table | 0.301955 vs 0.3020 | 5e-5 | pass |
| 3 | GPS + EMA, seed 202 | raw_test vs run table | 0.289661 vs 0.2897 | 5e-5 | pass |
| 3 | GPS + EMA, seed 202 | ema_test vs run table | 0.294653 vs 0.2947 | 5e-5 | pass |
| 3 | GPS + EMA, seed 202 | best raw epoch (1-based) vs run table | 51 vs 51 | exact | pass |
| A | GPS + EMA, seed 202 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | GPS + EMA, seed 202 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | GPS + EMA, seed 202 | config hash = prereg.json; seeds = prereg.json | 03eeeb0655c2d504 vs 03eeeb0655c2d504; [101, 202, 323, 432, 543] | exact | pass |
| A | GPS + EMA, seed 202 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | GPS + EMA, seed 202 | parameter count | 9,744,860 vs 9,744,860 | exact | pass |
| 1 | GPS + EMA, seed 323 | raw: selected epoch = first argmax of the val_ap curve | final 52 (1-based 53), argmax 52, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 323 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.294799 vs 0.294799 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 323 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.298359 vs 0.298363 (diff 4.4e-06) | 0.0001 | pass |
| 4 | GPS + EMA, seed 323 | raw: npz epoch = selected epoch | 52 vs 52 | exact | pass |
| 4 | GPS + EMA, seed 323 | raw: SHA-256 (16 hex) of best.pt = final | 7a53e25a43d537af vs 7a53e25a43d537af | exact | pass |
| 4 | GPS + EMA, seed 323 | raw: epoch stored in best.pt = selected epoch | 52 vs 52 | exact | pass |
| 1 | GPS + EMA, seed 323 | ema: selected epoch = first argmax of the ema_val_ap curve | final 36 (1-based 37), argmax 36, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 323 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.299415 vs 0.299415 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 323 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.304330 vs 0.304330 (diff 2.9e-08) | 0.0001 | pass |
| 4 | GPS + EMA, seed 323 | ema: npz epoch = selected epoch | 36 vs 36 | exact | pass |
| 4 | GPS + EMA, seed 323 | ema: SHA-256 (16 hex) of best_ema.pt = final | aeb61340593a53c4 vs aeb61340593a53c4 | exact | pass |
| 4 | GPS + EMA, seed 323 | ema: epoch stored in best_ema.pt = selected epoch | 36 vs 36 | exact | pass |
| 3 | GPS + EMA, seed 323 | raw_val vs run table | 0.298363 vs 0.2984 | 5e-5 | pass |
| 3 | GPS + EMA, seed 323 | raw_test vs run table | 0.294799 vs 0.2948 | 5e-5 | pass |
| 3 | GPS + EMA, seed 323 | ema_test vs run table | 0.299415 vs 0.2994 | 5e-5 | pass |
| 3 | GPS + EMA, seed 323 | best raw epoch (1-based) vs run table | 53 vs 53 | exact | pass |
| A | GPS + EMA, seed 323 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | GPS + EMA, seed 323 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | GPS + EMA, seed 323 | config hash = prereg.json; seeds = prereg.json | 03eeeb0655c2d504 vs 03eeeb0655c2d504; [101, 202, 323, 432, 543] | exact | pass |
| A | GPS + EMA, seed 323 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | GPS + EMA, seed 323 | parameter count | 9,744,860 vs 9,744,860 | exact | pass |
| 1 | GPS + EMA, seed 432 | raw: selected epoch = first argmax of the val_ap curve | final 50 (1-based 51), argmax 50, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 432 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.291634 vs 0.291634 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 432 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.302837 vs 0.302837 (diff 3.9e-08) | 0.0001 | pass |
| 4 | GPS + EMA, seed 432 | raw: npz epoch = selected epoch | 50 vs 50 | exact | pass |
| 4 | GPS + EMA, seed 432 | raw: SHA-256 (16 hex) of best.pt = final | 4f2b0e20b405e84c vs 4f2b0e20b405e84c | exact | pass |
| 4 | GPS + EMA, seed 432 | raw: epoch stored in best.pt = selected epoch | 50 vs 50 | exact | pass |
| 1 | GPS + EMA, seed 432 | ema: selected epoch = first argmax of the ema_val_ap curve | final 49 (1-based 50), argmax 49, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 432 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.299826 vs 0.299826 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 432 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.308345 vs 0.308346 (diff 8.8e-07) | 0.0001 | pass |
| 4 | GPS + EMA, seed 432 | ema: npz epoch = selected epoch | 49 vs 49 | exact | pass |
| 4 | GPS + EMA, seed 432 | ema: SHA-256 (16 hex) of best_ema.pt = final | 2af70df2c9c6656a vs 2af70df2c9c6656a | exact | pass |
| 4 | GPS + EMA, seed 432 | ema: epoch stored in best_ema.pt = selected epoch | 49 vs 49 | exact | pass |
| 3 | GPS + EMA, seed 432 | raw_val vs run table | 0.302837 vs 0.3028 | 5e-5 | pass |
| 3 | GPS + EMA, seed 432 | raw_test vs run table | 0.291634 vs 0.2916 | 5e-5 | pass |
| 3 | GPS + EMA, seed 432 | ema_test vs run table | 0.299826 vs 0.2998 | 5e-5 | pass |
| 3 | GPS + EMA, seed 432 | best raw epoch (1-based) vs run table | 51 vs 51 | exact | pass |
| A | GPS + EMA, seed 432 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | GPS + EMA, seed 432 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | GPS + EMA, seed 432 | config hash = prereg.json; seeds = prereg.json | 03eeeb0655c2d504 vs 03eeeb0655c2d504; [101, 202, 323, 432, 543] | exact | pass |
| A | GPS + EMA, seed 432 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | GPS + EMA, seed 432 | parameter count | 9,744,860 vs 9,744,860 | exact | pass |
| 1 | GPS + EMA, seed 543 | raw: selected epoch = first argmax of the val_ap curve | final 50 (1-based 51), argmax 50, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 543 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.286053 vs 0.286053 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 543 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.304049 vs 0.304048 (diff 9.9e-07) | 0.0001 | pass |
| 4 | GPS + EMA, seed 543 | raw: npz epoch = selected epoch | 50 vs 50 | exact | pass |
| 4 | GPS + EMA, seed 543 | raw: SHA-256 (16 hex) of best.pt = final | 046e36129007f857 vs 046e36129007f857 | exact | pass |
| 4 | GPS + EMA, seed 543 | raw: epoch stored in best.pt = selected epoch | 50 vs 50 | exact | pass |
| 1 | GPS + EMA, seed 543 | ema: selected epoch = first argmax of the ema_val_ap curve | final 47 (1-based 48), argmax 47, ties at max 1 | exact | pass |
| 2 | GPS + EMA, seed 543 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.296429 vs 0.296429 (diff 0.0e+00) | 0.0001 | pass |
| 2 | GPS + EMA, seed 543 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.309840 vs 0.309838 (diff 1.8e-06) | 0.0001 | pass |
| 4 | GPS + EMA, seed 543 | ema: npz epoch = selected epoch | 47 vs 47 | exact | pass |
| 4 | GPS + EMA, seed 543 | ema: SHA-256 (16 hex) of best_ema.pt = final | 82633e36873ae336 vs 82633e36873ae336 | exact | pass |
| 4 | GPS + EMA, seed 543 | ema: epoch stored in best_ema.pt = selected epoch | 47 vs 47 | exact | pass |
| 3 | GPS + EMA, seed 543 | raw_val vs run table | 0.304048 vs 0.3040 | 5e-5 | pass |
| 3 | GPS + EMA, seed 543 | raw_test vs run table | 0.286053 vs 0.2861 | 5e-5 | pass |
| 3 | GPS + EMA, seed 543 | ema_test vs run table | 0.296429 vs 0.2964 | 5e-5 | pass |
| 3 | GPS + EMA, seed 543 | best raw epoch (1-based) vs run table | 51 vs 51 | exact | pass |
| A | GPS + EMA, seed 543 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | GPS + EMA, seed 543 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | GPS + EMA, seed 543 | config hash = prereg.json; seeds = prereg.json | 03eeeb0655c2d504 vs 03eeeb0655c2d504; [101, 202, 323, 432, 543] | exact | pass |
| A | GPS + EMA, seed 543 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | GPS + EMA, seed 543 | parameter count | 9,744,860 vs 9,744,860 | exact | pass |
| 1 | PairHGT, seed 101 | raw: selected epoch = first argmax of the val_ap curve | final 38 (1-based 39), argmax 38, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 101 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.294281 vs 0.294281 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 101 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.305616 vs 0.305614 (diff 1.4e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 101 | raw: npz epoch = selected epoch | 38 vs 38 | exact | pass |
| 4 | PairHGT, seed 101 | raw: SHA-256 (16 hex) of best.pt = final | 9b95f2efb098f39a vs 9b95f2efb098f39a | exact | pass |
| 4 | PairHGT, seed 101 | raw: epoch stored in best.pt = selected epoch | 38 vs 38 | exact | pass |
| 1 | PairHGT, seed 101 | ema: selected epoch = first argmax of the ema_val_ap curve | final 39 (1-based 40), argmax 39, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 101 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.304252 vs 0.304252 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 101 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.313085 vs 0.313083 (diff 2.6e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 101 | ema: npz epoch = selected epoch | 39 vs 39 | exact | pass |
| 4 | PairHGT, seed 101 | ema: SHA-256 (16 hex) of best_ema.pt = final | 318f47e9f035602d vs 318f47e9f035602d | exact | pass |
| 4 | PairHGT, seed 101 | ema: epoch stored in best_ema.pt = selected epoch | 39 vs 39 | exact | pass |
| 3 | PairHGT, seed 101 | raw_val vs run table | 0.305614 vs 0.3056 | 5e-5 | pass |
| 3 | PairHGT, seed 101 | raw_test vs run table | 0.294281 vs 0.2943 | 5e-5 | pass |
| 3 | PairHGT, seed 101 | ema_test vs run table | 0.304252 vs 0.3043 | 5e-5 | pass |
| 3 | PairHGT, seed 101 | best raw epoch (1-based) vs run table | 39 vs 39 | exact | pass |
| A | PairHGT, seed 101 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | PairHGT, seed 101 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | PairHGT, seed 101 | config hash = prereg.json; seeds = prereg.json | 9171049c2c7acf57 vs 9171049c2c7acf57; [101, 202, 323, 432, 543] | exact | pass |
| A | PairHGT, seed 101 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | PairHGT, seed 101 | parameter count | 9,751,972 vs 9,751,972 | exact | pass |
| 1 | PairHGT, seed 202 | raw: selected epoch = first argmax of the val_ap curve | final 61 (1-based 62), argmax 61, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 202 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.296340 vs 0.296340 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 202 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.303646 vs 0.303643 (diff 2.6e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 202 | raw: npz epoch = selected epoch | 61 vs 61 | exact | pass |
| 4 | PairHGT, seed 202 | raw: SHA-256 (16 hex) of best.pt = final | fbbae1545cef063e vs fbbae1545cef063e | exact | pass |
| 4 | PairHGT, seed 202 | raw: epoch stored in best.pt = selected epoch | 61 vs 61 | exact | pass |
| 1 | PairHGT, seed 202 | ema: selected epoch = first argmax of the ema_val_ap curve | final 47 (1-based 48), argmax 47, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 202 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.306191 vs 0.306191 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 202 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.309681 vs 0.309681 (diff 5.8e-07) | 0.0001 | pass |
| 4 | PairHGT, seed 202 | ema: npz epoch = selected epoch | 47 vs 47 | exact | pass |
| 4 | PairHGT, seed 202 | ema: SHA-256 (16 hex) of best_ema.pt = final | 2c027edbaf496eb6 vs 2c027edbaf496eb6 | exact | pass |
| 4 | PairHGT, seed 202 | ema: epoch stored in best_ema.pt = selected epoch | 47 vs 47 | exact | pass |
| 3 | PairHGT, seed 202 | raw_val vs run table | 0.303643 vs 0.3036 | 5e-5 | pass |
| 3 | PairHGT, seed 202 | raw_test vs run table | 0.296340 vs 0.2963 | 5e-5 | pass |
| 3 | PairHGT, seed 202 | ema_test vs run table | 0.306191 vs 0.3062 | 5e-5 | pass |
| 3 | PairHGT, seed 202 | best raw epoch (1-based) vs run table | 62 vs 62 | exact | pass |
| A | PairHGT, seed 202 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | PairHGT, seed 202 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | PairHGT, seed 202 | config hash = prereg.json; seeds = prereg.json | 9171049c2c7acf57 vs 9171049c2c7acf57; [101, 202, 323, 432, 543] | exact | pass |
| A | PairHGT, seed 202 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | PairHGT, seed 202 | parameter count | 9,751,972 vs 9,751,972 | exact | pass |
| 1 | PairHGT, seed 323 | raw: selected epoch = first argmax of the val_ap curve | final 49 (1-based 50), argmax 49, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 323 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.296697 vs 0.296697 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 323 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.300508 vs 0.300503 (diff 5.7e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 323 | raw: npz epoch = selected epoch | 49 vs 49 | exact | pass |
| 4 | PairHGT, seed 323 | raw: SHA-256 (16 hex) of best.pt = final | 62aceb9817615f6e vs 62aceb9817615f6e | exact | pass |
| 4 | PairHGT, seed 323 | raw: epoch stored in best.pt = selected epoch | 49 vs 49 | exact | pass |
| 1 | PairHGT, seed 323 | ema: selected epoch = first argmax of the ema_val_ap curve | final 44 (1-based 45), argmax 44, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 323 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.305003 vs 0.305003 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 323 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.306522 vs 0.306507 (diff 1.5e-05) | 0.0001 | pass |
| 4 | PairHGT, seed 323 | ema: npz epoch = selected epoch | 44 vs 44 | exact | pass |
| 4 | PairHGT, seed 323 | ema: SHA-256 (16 hex) of best_ema.pt = final | a9abbace1d4c6de6 vs a9abbace1d4c6de6 | exact | pass |
| 4 | PairHGT, seed 323 | ema: epoch stored in best_ema.pt = selected epoch | 44 vs 44 | exact | pass |
| 3 | PairHGT, seed 323 | raw_val vs run table | 0.300503 vs 0.3005 | 5e-5 | pass |
| 3 | PairHGT, seed 323 | raw_test vs run table | 0.296697 vs 0.2967 | 5e-5 | pass |
| 3 | PairHGT, seed 323 | ema_test vs run table | 0.305003 vs 0.3050 | 5e-5 | pass |
| 3 | PairHGT, seed 323 | best raw epoch (1-based) vs run table | 50 vs 50 | exact | pass |
| A | PairHGT, seed 323 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | PairHGT, seed 323 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | PairHGT, seed 323 | config hash = prereg.json; seeds = prereg.json | 9171049c2c7acf57 vs 9171049c2c7acf57; [101, 202, 323, 432, 543] | exact | pass |
| A | PairHGT, seed 323 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | PairHGT, seed 323 | parameter count | 9,751,972 vs 9,751,972 | exact | pass |
| 1 | PairHGT, seed 432 | raw: selected epoch = first argmax of the val_ap curve | final 47 (1-based 48), argmax 47, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 432 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.298221 vs 0.298221 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 432 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.304536 vs 0.304534 (diff 1.7e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 432 | raw: npz epoch = selected epoch | 47 vs 47 | exact | pass |
| 4 | PairHGT, seed 432 | raw: SHA-256 (16 hex) of best.pt = final | f0b074e34ed1efee vs f0b074e34ed1efee | exact | pass |
| 4 | PairHGT, seed 432 | raw: epoch stored in best.pt = selected epoch | 47 vs 47 | exact | pass |
| 1 | PairHGT, seed 432 | ema: selected epoch = first argmax of the ema_val_ap curve | final 40 (1-based 41), argmax 40, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 432 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.311865 vs 0.311865 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 432 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.311817 vs 0.311816 (diff 1.5e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 432 | ema: npz epoch = selected epoch | 40 vs 40 | exact | pass |
| 4 | PairHGT, seed 432 | ema: SHA-256 (16 hex) of best_ema.pt = final | 22a83868372d3d45 vs 22a83868372d3d45 | exact | pass |
| 4 | PairHGT, seed 432 | ema: epoch stored in best_ema.pt = selected epoch | 40 vs 40 | exact | pass |
| 3 | PairHGT, seed 432 | raw_val vs run table | 0.304534 vs 0.3045 | 5e-5 | pass |
| 3 | PairHGT, seed 432 | raw_test vs run table | 0.298221 vs 0.2982 | 5e-5 | pass |
| 3 | PairHGT, seed 432 | ema_test vs run table | 0.311865 vs 0.3119 | 5e-5 | pass |
| 3 | PairHGT, seed 432 | best raw epoch (1-based) vs run table | 48 vs 48 | exact | pass |
| A | PairHGT, seed 432 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | PairHGT, seed 432 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | PairHGT, seed 432 | config hash = prereg.json; seeds = prereg.json | 9171049c2c7acf57 vs 9171049c2c7acf57; [101, 202, 323, 432, 543] | exact | pass |
| A | PairHGT, seed 432 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | PairHGT, seed 432 | parameter count | 9,751,972 vs 9,751,972 | exact | pass |
| 1 | PairHGT, seed 543 | raw: selected epoch = first argmax of the val_ap curve | final 38 (1-based 39), argmax 38, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 543 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.296193 vs 0.296193 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 543 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.302811 vs 0.302811 (diff 4.0e-07) | 0.0001 | pass |
| 4 | PairHGT, seed 543 | raw: npz epoch = selected epoch | 38 vs 38 | exact | pass |
| 4 | PairHGT, seed 543 | raw: SHA-256 (16 hex) of best.pt = final | 7d5ff8c9744a504e vs 7d5ff8c9744a504e | exact | pass |
| 4 | PairHGT, seed 543 | raw: epoch stored in best.pt = selected epoch | 38 vs 38 | exact | pass |
| 1 | PairHGT, seed 543 | ema: selected epoch = first argmax of the ema_val_ap curve | final 34 (1-based 35), argmax 34, ties at max 1 | exact | pass |
| 2 | PairHGT, seed 543 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.303255 vs 0.303255 (diff 0.0e+00) | 0.0001 | pass |
| 2 | PairHGT, seed 543 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.309024 vs 0.309026 (diff 1.6e-06) | 0.0001 | pass |
| 4 | PairHGT, seed 543 | ema: npz epoch = selected epoch | 34 vs 34 | exact | pass |
| 4 | PairHGT, seed 543 | ema: SHA-256 (16 hex) of best_ema.pt = final | 051832befa82df9e vs 051832befa82df9e | exact | pass |
| 4 | PairHGT, seed 543 | ema: epoch stored in best_ema.pt = selected epoch | 34 vs 34 | exact | pass |
| 3 | PairHGT, seed 543 | raw_val vs run table | 0.302811 vs 0.3028 | 5e-5 | pass |
| 3 | PairHGT, seed 543 | raw_test vs run table | 0.296193 vs 0.2962 | 5e-5 | pass |
| 3 | PairHGT, seed 543 | ema_test vs run table | 0.303255 vs 0.3033 | 5e-5 | pass |
| 3 | PairHGT, seed 543 | best raw epoch (1-based) vs run table | 39 vs 39 | exact | pass |
| A | PairHGT, seed 543 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | PairHGT, seed 543 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | PairHGT, seed 543 | config hash = prereg.json; seeds = prereg.json | 9171049c2c7acf57 vs 9171049c2c7acf57; [101, 202, 323, 432, 543] | exact | pass |
| A | PairHGT, seed 543 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | PairHGT, seed 543 | parameter count | 9,751,972 vs 9,751,972 | exact | pass |
| 1 | Gate fixed at 1, seed 101 | raw: selected epoch = first argmax of the val_ap curve | final 90 (1-based 91), argmax 90, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 101 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.290942 vs 0.290942 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 101 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.297301 vs 0.297300 (diff 1.0e-06) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 101 | raw: npz epoch = selected epoch | 90 vs 90 | exact | pass |
| 4 | Gate fixed at 1, seed 101 | raw: SHA-256 (16 hex) of best.pt = final | a2b1922aa00b6629 vs a2b1922aa00b6629 | exact | pass |
| 4 | Gate fixed at 1, seed 101 | raw: epoch stored in best.pt = selected epoch | 90 vs 90 | exact | pass |
| 1 | Gate fixed at 1, seed 101 | ema: selected epoch = first argmax of the ema_val_ap curve | final 91 (1-based 92), argmax 91, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 101 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.291576 vs 0.291576 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 101 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.297015 vs 0.297015 (diff 1.2e-07) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 101 | ema: npz epoch = selected epoch | 91 vs 91 | exact | pass |
| 4 | Gate fixed at 1, seed 101 | ema: SHA-256 (16 hex) of best_ema.pt = final | 95aa663dcf7b529a vs 95aa663dcf7b529a | exact | pass |
| 4 | Gate fixed at 1, seed 101 | ema: epoch stored in best_ema.pt = selected epoch | 91 vs 91 | exact | pass |
| 3 | Gate fixed at 1, seed 101 | raw_val vs run table | 0.297300 vs 0.2973 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 101 | raw_test vs run table | 0.290942 vs 0.2909 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 101 | ema_test vs run table | 0.291576 vs 0.2916 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 101 | best raw epoch (1-based) vs run table | 91 vs 91 | exact | pass |
| A | Gate fixed at 1, seed 101 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate fixed at 1, seed 101 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate fixed at 1, seed 101 | config hash = prereg.json; seeds = prereg.json | f924dd96f7aefd19 vs f924dd96f7aefd19; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate fixed at 1, seed 101 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate fixed at 1, seed 101 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate fixed at 1, seed 202 | raw: selected epoch = first argmax of the val_ap curve | final 48 (1-based 49), argmax 48, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 202 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.293596 vs 0.293596 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 202 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.300264 vs 0.300264 (diff 5.0e-07) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 202 | raw: npz epoch = selected epoch | 48 vs 48 | exact | pass |
| 4 | Gate fixed at 1, seed 202 | raw: SHA-256 (16 hex) of best.pt = final | 160476766a187970 vs 160476766a187970 | exact | pass |
| 4 | Gate fixed at 1, seed 202 | raw: epoch stored in best.pt = selected epoch | 48 vs 48 | exact | pass |
| 1 | Gate fixed at 1, seed 202 | ema: selected epoch = first argmax of the ema_val_ap curve | final 40 (1-based 41), argmax 40, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 202 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.302627 vs 0.302627 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 202 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.307819 vs 0.307833 (diff 1.5e-05) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 202 | ema: npz epoch = selected epoch | 40 vs 40 | exact | pass |
| 4 | Gate fixed at 1, seed 202 | ema: SHA-256 (16 hex) of best_ema.pt = final | ab0970db0830cfa1 vs ab0970db0830cfa1 | exact | pass |
| 4 | Gate fixed at 1, seed 202 | ema: epoch stored in best_ema.pt = selected epoch | 40 vs 40 | exact | pass |
| 3 | Gate fixed at 1, seed 202 | raw_val vs run table | 0.300264 vs 0.3003 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 202 | raw_test vs run table | 0.293596 vs 0.2936 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 202 | ema_test vs run table | 0.302627 vs 0.3026 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 202 | best raw epoch (1-based) vs run table | 49 vs 49 | exact | pass |
| A | Gate fixed at 1, seed 202 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate fixed at 1, seed 202 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate fixed at 1, seed 202 | config hash = prereg.json; seeds = prereg.json | f924dd96f7aefd19 vs f924dd96f7aefd19; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate fixed at 1, seed 202 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate fixed at 1, seed 202 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate fixed at 1, seed 323 | raw: selected epoch = first argmax of the val_ap curve | final 38 (1-based 39), argmax 38, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 323 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.293788 vs 0.293788 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 323 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.306425 vs 0.306419 (diff 5.3e-06) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 323 | raw: npz epoch = selected epoch | 38 vs 38 | exact | pass |
| 4 | Gate fixed at 1, seed 323 | raw: SHA-256 (16 hex) of best.pt = final | aad5190f3c3e1464 vs aad5190f3c3e1464 | exact | pass |
| 4 | Gate fixed at 1, seed 323 | raw: epoch stored in best.pt = selected epoch | 38 vs 38 | exact | pass |
| 1 | Gate fixed at 1, seed 323 | ema: selected epoch = first argmax of the ema_val_ap curve | final 47 (1-based 48), argmax 47, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 323 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.304259 vs 0.304259 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 323 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.311746 vs 0.311745 (diff 9.5e-07) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 323 | ema: npz epoch = selected epoch | 47 vs 47 | exact | pass |
| 4 | Gate fixed at 1, seed 323 | ema: SHA-256 (16 hex) of best_ema.pt = final | 149236289eb7fcb3 vs 149236289eb7fcb3 | exact | pass |
| 4 | Gate fixed at 1, seed 323 | ema: epoch stored in best_ema.pt = selected epoch | 47 vs 47 | exact | pass |
| 3 | Gate fixed at 1, seed 323 | raw_val vs run table | 0.306419 vs 0.3064 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 323 | raw_test vs run table | 0.293788 vs 0.2938 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 323 | ema_test vs run table | 0.304259 vs 0.3043 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 323 | best raw epoch (1-based) vs run table | 39 vs 39 | exact | pass |
| A | Gate fixed at 1, seed 323 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate fixed at 1, seed 323 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate fixed at 1, seed 323 | config hash = prereg.json; seeds = prereg.json | f924dd96f7aefd19 vs f924dd96f7aefd19; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate fixed at 1, seed 323 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate fixed at 1, seed 323 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate fixed at 1, seed 432 | raw: selected epoch = first argmax of the val_ap curve | final 54 (1-based 55), argmax 54, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 432 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.296841 vs 0.296841 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 432 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.303626 vs 0.303625 (diff 3.9e-07) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 432 | raw: npz epoch = selected epoch | 54 vs 54 | exact | pass |
| 4 | Gate fixed at 1, seed 432 | raw: SHA-256 (16 hex) of best.pt = final | 10452fe934070e98 vs 10452fe934070e98 | exact | pass |
| 4 | Gate fixed at 1, seed 432 | raw: epoch stored in best.pt = selected epoch | 54 vs 54 | exact | pass |
| 1 | Gate fixed at 1, seed 432 | ema: selected epoch = first argmax of the ema_val_ap curve | final 44 (1-based 45), argmax 44, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 432 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.307160 vs 0.307160 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 432 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.309966 vs 0.309967 (diff 1.1e-06) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 432 | ema: npz epoch = selected epoch | 44 vs 44 | exact | pass |
| 4 | Gate fixed at 1, seed 432 | ema: SHA-256 (16 hex) of best_ema.pt = final | d0f76fe82f1fd3b7 vs d0f76fe82f1fd3b7 | exact | pass |
| 4 | Gate fixed at 1, seed 432 | ema: epoch stored in best_ema.pt = selected epoch | 44 vs 44 | exact | pass |
| 3 | Gate fixed at 1, seed 432 | raw_val vs run table | 0.303625 vs 0.3036 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 432 | raw_test vs run table | 0.296841 vs 0.2968 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 432 | ema_test vs run table | 0.307160 vs 0.3072 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 432 | best raw epoch (1-based) vs run table | 55 vs 55 | exact | pass |
| A | Gate fixed at 1, seed 432 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate fixed at 1, seed 432 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate fixed at 1, seed 432 | config hash = prereg.json; seeds = prereg.json | f924dd96f7aefd19 vs f924dd96f7aefd19; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate fixed at 1, seed 432 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate fixed at 1, seed 432 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate fixed at 1, seed 543 | raw: selected epoch = first argmax of the val_ap curve | final 55 (1-based 56), argmax 55, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 543 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.290730 vs 0.290730 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 543 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.302003 vs 0.301998 (diff 4.7e-06) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 543 | raw: npz epoch = selected epoch | 55 vs 55 | exact | pass |
| 4 | Gate fixed at 1, seed 543 | raw: SHA-256 (16 hex) of best.pt = final | 2790285114604063 vs 2790285114604063 | exact | pass |
| 4 | Gate fixed at 1, seed 543 | raw: epoch stored in best.pt = selected epoch | 55 vs 55 | exact | pass |
| 1 | Gate fixed at 1, seed 543 | ema: selected epoch = first argmax of the ema_val_ap curve | final 52 (1-based 53), argmax 52, ties at max 1 | exact | pass |
| 2 | Gate fixed at 1, seed 543 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.296305 vs 0.296305 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate fixed at 1, seed 543 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.307337 vs 0.307338 (diff 7.3e-07) | 0.0001 | pass |
| 4 | Gate fixed at 1, seed 543 | ema: npz epoch = selected epoch | 52 vs 52 | exact | pass |
| 4 | Gate fixed at 1, seed 543 | ema: SHA-256 (16 hex) of best_ema.pt = final | 832908dcc36c9fc8 vs 832908dcc36c9fc8 | exact | pass |
| 4 | Gate fixed at 1, seed 543 | ema: epoch stored in best_ema.pt = selected epoch | 52 vs 52 | exact | pass |
| 3 | Gate fixed at 1, seed 543 | raw_val vs run table | 0.301998 vs 0.3020 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 543 | raw_test vs run table | 0.290730 vs 0.2907 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 543 | ema_test vs run table | 0.296305 vs 0.2963 | 5e-5 | pass |
| 3 | Gate fixed at 1, seed 543 | best raw epoch (1-based) vs run table | 56 vs 56 | exact | pass |
| A | Gate fixed at 1, seed 543 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate fixed at 1, seed 543 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate fixed at 1, seed 543 | config hash = prereg.json; seeds = prereg.json | f924dd96f7aefd19 vs f924dd96f7aefd19; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate fixed at 1, seed 543 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate fixed at 1, seed 543 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate only, seed 101 | raw: selected epoch = first argmax of the val_ap curve | final 41 (1-based 42), argmax 41, ties at max 1 | exact | pass |
| 2 | Gate only, seed 101 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.292730 vs 0.292730 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 101 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.297937 vs 0.297942 (diff 4.9e-06) | 0.0001 | pass |
| 4 | Gate only, seed 101 | raw: npz epoch = selected epoch | 41 vs 41 | exact | pass |
| 4 | Gate only, seed 101 | raw: SHA-256 (16 hex) of best.pt = final | 98a4cdd54db0193a vs 98a4cdd54db0193a | exact | pass |
| 4 | Gate only, seed 101 | raw: epoch stored in best.pt = selected epoch | 41 vs 41 | exact | pass |
| 1 | Gate only, seed 101 | ema: selected epoch = first argmax of the ema_val_ap curve | final 36 (1-based 37), argmax 36, ties at max 1 | exact | pass |
| 2 | Gate only, seed 101 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.301427 vs 0.301427 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 101 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.306414 vs 0.306411 (diff 3.3e-06) | 0.0001 | pass |
| 4 | Gate only, seed 101 | ema: npz epoch = selected epoch | 36 vs 36 | exact | pass |
| 4 | Gate only, seed 101 | ema: SHA-256 (16 hex) of best_ema.pt = final | de736d12bfb46d53 vs de736d12bfb46d53 | exact | pass |
| 4 | Gate only, seed 101 | ema: epoch stored in best_ema.pt = selected epoch | 36 vs 36 | exact | pass |
| 3 | Gate only, seed 101 | raw_val vs run table | 0.297942 vs 0.2979 | 5e-5 | pass |
| 3 | Gate only, seed 101 | raw_test vs run table | 0.292730 vs 0.2927 | 5e-5 | pass |
| 3 | Gate only, seed 101 | ema_test vs run table | 0.301427 vs 0.3014 | 5e-5 | pass |
| 3 | Gate only, seed 101 | best raw epoch (1-based) vs run table | 42 vs 42 | exact | pass |
| A | Gate only, seed 101 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate only, seed 101 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate only, seed 101 | config hash = prereg.json; seeds = prereg.json | 131dbd9447481a4c vs 131dbd9447481a4c; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate only, seed 101 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate only, seed 101 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate only, seed 202 | raw: selected epoch = first argmax of the val_ap curve | final 45 (1-based 46), argmax 45, ties at max 1 | exact | pass |
| 2 | Gate only, seed 202 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.291404 vs 0.291404 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 202 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.301833 vs 0.301798 (diff 3.5e-05) | 0.0001 | pass |
| 4 | Gate only, seed 202 | raw: npz epoch = selected epoch | 45 vs 45 | exact | pass |
| 4 | Gate only, seed 202 | raw: SHA-256 (16 hex) of best.pt = final | 701385a1107cd0f2 vs 701385a1107cd0f2 | exact | pass |
| 4 | Gate only, seed 202 | raw: epoch stored in best.pt = selected epoch | 45 vs 45 | exact | pass |
| 1 | Gate only, seed 202 | ema: selected epoch = first argmax of the ema_val_ap curve | final 43 (1-based 44), argmax 43, ties at max 1 | exact | pass |
| 2 | Gate only, seed 202 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.300200 vs 0.300200 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 202 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.308662 vs 0.308660 (diff 1.7e-06) | 0.0001 | pass |
| 4 | Gate only, seed 202 | ema: npz epoch = selected epoch | 43 vs 43 | exact | pass |
| 4 | Gate only, seed 202 | ema: SHA-256 (16 hex) of best_ema.pt = final | 9b09540ccf448cff vs 9b09540ccf448cff | exact | pass |
| 4 | Gate only, seed 202 | ema: epoch stored in best_ema.pt = selected epoch | 43 vs 43 | exact | pass |
| 3 | Gate only, seed 202 | raw_val vs run table | 0.301798 vs 0.3018 | 5e-5 | pass |
| 3 | Gate only, seed 202 | raw_test vs run table | 0.291404 vs 0.2914 | 5e-5 | pass |
| 3 | Gate only, seed 202 | ema_test vs run table | 0.300200 vs 0.3002 | 5e-5 | pass |
| 3 | Gate only, seed 202 | best raw epoch (1-based) vs run table | 46 vs 46 | exact | pass |
| A | Gate only, seed 202 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate only, seed 202 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate only, seed 202 | config hash = prereg.json; seeds = prereg.json | 131dbd9447481a4c vs 131dbd9447481a4c; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate only, seed 202 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate only, seed 202 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate only, seed 323 | raw: selected epoch = first argmax of the val_ap curve | final 36 (1-based 37), argmax 36, ties at max 1 | exact | pass |
| 2 | Gate only, seed 323 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.291727 vs 0.291727 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 323 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.299138 vs 0.299138 (diff 1.5e-08) | 0.0001 | pass |
| 4 | Gate only, seed 323 | raw: npz epoch = selected epoch | 36 vs 36 | exact | pass |
| 4 | Gate only, seed 323 | raw: SHA-256 (16 hex) of best.pt = final | cc2ae36a8b786a43 vs cc2ae36a8b786a43 | exact | pass |
| 4 | Gate only, seed 323 | raw: epoch stored in best.pt = selected epoch | 36 vs 36 | exact | pass |
| 1 | Gate only, seed 323 | ema: selected epoch = first argmax of the ema_val_ap curve | final 43 (1-based 44), argmax 43, ties at max 1 | exact | pass |
| 2 | Gate only, seed 323 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.299868 vs 0.299868 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 323 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.307286 vs 0.307280 (diff 6.6e-06) | 0.0001 | pass |
| 4 | Gate only, seed 323 | ema: npz epoch = selected epoch | 43 vs 43 | exact | pass |
| 4 | Gate only, seed 323 | ema: SHA-256 (16 hex) of best_ema.pt = final | 27995383784ef896 vs 27995383784ef896 | exact | pass |
| 4 | Gate only, seed 323 | ema: epoch stored in best_ema.pt = selected epoch | 43 vs 43 | exact | pass |
| 3 | Gate only, seed 323 | raw_val vs run table | 0.299138 vs 0.2991 | 5e-5 | pass |
| 3 | Gate only, seed 323 | raw_test vs run table | 0.291727 vs 0.2917 | 5e-5 | pass |
| 3 | Gate only, seed 323 | ema_test vs run table | 0.299868 vs 0.2999 | 5e-5 | pass |
| 3 | Gate only, seed 323 | best raw epoch (1-based) vs run table | 37 vs 37 | exact | pass |
| A | Gate only, seed 323 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate only, seed 323 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate only, seed 323 | config hash = prereg.json; seeds = prereg.json | 131dbd9447481a4c vs 131dbd9447481a4c; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate only, seed 323 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate only, seed 323 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate only, seed 432 | raw: selected epoch = first argmax of the val_ap curve | final 49 (1-based 50), argmax 49, ties at max 1 | exact | pass |
| 2 | Gate only, seed 432 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.294312 vs 0.294312 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 432 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.303170 vs 0.303169 (diff 6.1e-07) | 0.0001 | pass |
| 4 | Gate only, seed 432 | raw: npz epoch = selected epoch | 49 vs 49 | exact | pass |
| 4 | Gate only, seed 432 | raw: SHA-256 (16 hex) of best.pt = final | cbd8e5741894deab vs cbd8e5741894deab | exact | pass |
| 4 | Gate only, seed 432 | raw: epoch stored in best.pt = selected epoch | 49 vs 49 | exact | pass |
| 1 | Gate only, seed 432 | ema: selected epoch = first argmax of the ema_val_ap curve | final 37 (1-based 38), argmax 37, ties at max 1 | exact | pass |
| 2 | Gate only, seed 432 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.302991 vs 0.302991 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 432 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.309736 vs 0.309735 (diff 3.7e-07) | 0.0001 | pass |
| 4 | Gate only, seed 432 | ema: npz epoch = selected epoch | 37 vs 37 | exact | pass |
| 4 | Gate only, seed 432 | ema: SHA-256 (16 hex) of best_ema.pt = final | 2f33aae28ea9ec76 vs 2f33aae28ea9ec76 | exact | pass |
| 4 | Gate only, seed 432 | ema: epoch stored in best_ema.pt = selected epoch | 37 vs 37 | exact | pass |
| 3 | Gate only, seed 432 | raw_val vs run table | 0.303169 vs 0.3032 | 5e-5 | pass |
| 3 | Gate only, seed 432 | raw_test vs run table | 0.294312 vs 0.2943 | 5e-5 | pass |
| 3 | Gate only, seed 432 | ema_test vs run table | 0.302991 vs 0.3030 | 5e-5 | pass |
| 3 | Gate only, seed 432 | best raw epoch (1-based) vs run table | 50 vs 50 | exact | pass |
| A | Gate only, seed 432 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate only, seed 432 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate only, seed 432 | config hash = prereg.json; seeds = prereg.json | 131dbd9447481a4c vs 131dbd9447481a4c; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate only, seed 432 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate only, seed 432 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| 1 | Gate only, seed 543 | raw: selected epoch = first argmax of the val_ap curve | final 35 (1-based 36), argmax 35, ties at max 1 | exact | pass |
| 2 | Gate only, seed 543 | raw: test AP from saved logits (OGB Evaluator) vs final | 0.292073 vs 0.292073 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 543 | raw: val AP from saved logits (OGB Evaluator) vs final | 0.301066 vs 0.301067 (diff 1.2e-06) | 0.0001 | pass |
| 4 | Gate only, seed 543 | raw: npz epoch = selected epoch | 35 vs 35 | exact | pass |
| 4 | Gate only, seed 543 | raw: SHA-256 (16 hex) of best.pt = final | ed068a12bd3fa60a vs ed068a12bd3fa60a | exact | pass |
| 4 | Gate only, seed 543 | raw: epoch stored in best.pt = selected epoch | 35 vs 35 | exact | pass |
| 1 | Gate only, seed 543 | ema: selected epoch = first argmax of the ema_val_ap curve | final 36 (1-based 37), argmax 36, ties at max 1 | exact | pass |
| 2 | Gate only, seed 543 | ema: test AP from saved logits (OGB Evaluator) vs final | 0.299204 vs 0.299204 (diff 0.0e+00) | 0.0001 | pass |
| 2 | Gate only, seed 543 | ema: val AP from saved logits (OGB Evaluator) vs final | 0.308419 vs 0.308417 (diff 1.6e-06) | 0.0001 | pass |
| 4 | Gate only, seed 543 | ema: npz epoch = selected epoch | 36 vs 36 | exact | pass |
| 4 | Gate only, seed 543 | ema: SHA-256 (16 hex) of best_ema.pt = final | ff66d46bf2eb3831 vs ff66d46bf2eb3831 | exact | pass |
| 4 | Gate only, seed 543 | ema: epoch stored in best_ema.pt = selected epoch | 36 vs 36 | exact | pass |
| 3 | Gate only, seed 543 | raw_val vs run table | 0.301067 vs 0.3011 | 5e-5 | pass |
| 3 | Gate only, seed 543 | raw_test vs run table | 0.292073 vs 0.2921 | 5e-5 | pass |
| 3 | Gate only, seed 543 | ema_test vs run table | 0.299204 vs 0.2992 | 5e-5 | pass |
| 3 | Gate only, seed 543 | best raw epoch (1-based) vs run table | 36 vs 36 | exact | pass |
| A | Gate only, seed 543 | test passes = 2 (raw and EMA, once each) | 2 | exact | pass |
| A | Gate only, seed 543 | no skipped batches or steps (OOM, non-finite) | 0 | 0 | pass |
| A | Gate only, seed 543 | config hash = prereg.json; seeds = prereg.json | 131dbd9447481a4c vs 131dbd9447481a4c; [101, 202, 323, 432, 543] | exact | pass |
| A | Gate only, seed 543 | protocol, notebook version, 100 epochs, finished | v2_test_once, pairhgt-confirmatory-v2.0, 100, finished |  | pass |
| A | Gate only, seed 543 | parameter count | 9,751,632 vs 9,751,632 | exact | pass |
| B | all | same test and validation molecules (indices) and labels in all 40 npz files | identical | exact | pass |
| B | all | tasks with both classes (enter the macro AP) | test 127 of 128 (excluded: [45]); validation 127 of 128 |  | pass |
| 3 | PairHGT minus GPS + EMA | raw_val: mean and 95% t-interval (df 4) | full precision +0.00111 [-0.00056, +0.00278], i.e. +0.0011 [-0.0006, +0.0028]; task table +0.0011 [-0.0006, +0.0027]; from the 4-decimal per-seed inputs +0.00108 [-0.00055, +0.00271] | equal at 4 decimals | accepted (rounding) |
| 3 | PairHGT minus GPS + EMA | raw_test: mean and 95% t-interval (df 4) | full precision +0.00592 [+0.00211, +0.00973], i.e. +0.0059 [+0.0021, +0.0097]; task table +0.0059 [+0.0021, +0.0097]; from the 4-decimal per-seed inputs +0.00590 [+0.00211, +0.00969] | equal at 4 decimals | pass |
| 3 | PairHGT minus GPS + EMA | ema_test: mean and 95% t-interval (df 4) | full precision +0.00815 [+0.00392, +0.01238], i.e. +0.0082 [+0.0039, +0.0124]; task table +0.0082 [+0.0040, +0.0124]; from the 4-decimal per-seed inputs +0.00818 [+0.00396, +0.01240] | equal at 4 decimals | accepted (rounding) |
| 5 | PairHGT, seed 101 (EMA) | rebuilt EMA model: validation AP vs recorded | 0.313087 vs 0.313083 (diff 4.4e-06; max logit diff vs saved 4.0e-03) | 0.001 | pass |
| 5 | PairHGT, seed 202 (EMA) | rebuilt EMA model: validation AP vs recorded | 0.309680 vs 0.309681 (diff 6.3e-07; max logit diff vs saved 3.6e-03) | 0.001 | pass |
| 5 | PairHGT, seed 323 (EMA) | rebuilt EMA model: validation AP vs recorded | 0.306506 vs 0.306507 (diff 1.1e-06; max logit diff vs saved 3.6e-03) | 0.001 | pass |
| 5 | PairHGT, seed 432 (EMA) | rebuilt EMA model: validation AP vs recorded | 0.311818 vs 0.311816 (diff 2.4e-06; max logit diff vs saved 3.5e-03) | 0.001 | pass |
| 5 | PairHGT, seed 543 (EMA) | rebuilt EMA model: validation AP vs recorded | 0.309029 vs 0.309026 (diff 2.6e-06; max logit diff vs saved 3.2e-03) | 0.001 | pass |
