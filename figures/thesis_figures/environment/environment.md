# Environment record

Written 2026-11-19 17:09:13 by `scripts/collect_env.py`.

**The runs were made on this machine.** Evidence: GPU in the run records ['NVIDIA RTX A4000']; here ['NVIDIA RTX A4000']; platform in the run records ['Linux-7.0.0-42-generic-x86_64-with-glibc2.43']; here Linux-7.0.0-42-generic-x86_64-with-glibc2.43; torch in the run records ['2.11.0+cu128']; here 2.11.0+cu128; checkpoint paths recorded in `final` lie under this base folder: True.

## This machine

| Item | Value |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700; 12 physical cores, 20 logical; max 4900.0000 MHz, min 800.0000 MHz |
| RAM | 14.8 GB (swap 4.0 GB) |
| GPU 0 | NVIDIA RTX A4000, 16376 MiB, compute capability 8.6, driver 595.99.02, power limit 120.00 W (default 140.00 W, max 140.00 W), fan now 80 %, persistence Enabled |
| Disk of the base folder | filesystem ext4, total_gb 197, free_gb 104, type SSD (non-rotational), transport nvme, model SK hynix BC901 HFS512GEJ9X108N |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-42-generic (Linux-7.0.0-42-generic-x86_64-with-glibc2.43) |
| Python | 3.11.17 (conda environment `thesis`, <home>/miniconda3/envs/thesis/bin/python) |
| PyTorch | 2.11.0+cu128, CUDA runtime 12.8, cuDNN 9.19.0, CUDA available True (NVML based (no CUDA context created); CUDA_VISIBLE_DEVICES (not set)) |
| Packages | torch_geometric 2.8.0.post1, ogb 1.3.6, rdkit 2026.9.1, numpy 2.4.6, scipy 1.17.1, scikit_learn 1.9.1, pandas 3.0.6, matplotlib 3.11.2, tqdm 4.70.1 |

Full lists: `pip_freeze.txt`, `conda_list.txt`; GPU state: `nvidia_smi.txt` (serial numbers and UUIDs masked).

## Environment recorded in the runs

| Arm | Seed | GPU | torch | CUDA | PyG | OGB | Python | Platform | Loader workers | Notebook | Protocol | Config hash | Resumes | GPU hours | Max temp (C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPS + EMA | 101 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 03eeeb0655c2d504 | none | 4.93 | 92 |
| GPS + EMA | 202 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 03eeeb0655c2d504 | none | 4.90 | 89 |
| GPS + EMA | 323 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 03eeeb0655c2d504 | none | 4.90 | 89 |
| GPS + EMA | 432 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 03eeeb0655c2d504 | none | 4.89 | 89 |
| GPS + EMA | 543 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 03eeeb0655c2d504 | none | 4.90 | 89 |
| PairHGT | 101 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 9171049c2c7acf57 | 2026-11-11 16:07:21 from epoch 67 on NVIDIA RTX A4000 | 8.63 | 89 |
| PairHGT | 202 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 9171049c2c7acf57 | 2026-11-12 05:44:53 from epoch 68 on NVIDIA RTX A4000 | 8.55 | 89 |
| PairHGT | 323 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 9171049c2c7acf57 | 2026-11-13 01:16:24 from epoch 68 on NVIDIA RTX A4000 | 8.57 | 89 |
| PairHGT | 432 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 9171049c2c7acf57 | 2026-11-13 20:49:52 from epoch 68 on NVIDIA RTX A4000 | 8.58 | 89 |
| PairHGT | 543 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 9171049c2c7acf57 | 2026-11-14 05:29:23 from epoch 68 on NVIDIA RTX A4000 | 8.59 | 89 |
| Gate fixed at 1 | 101 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | f924dd96f7aefd19 | 2026-11-14 19:08:25 from epoch 79 on NVIDIA RTX A4000 | 7.43 | 89 |
| Gate fixed at 1 | 202 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | f924dd96f7aefd19 | 2026-11-15 16:06:29 from epoch 79 on NVIDIA RTX A4000 | 7.42 | 89 |
| Gate fixed at 1 | 323 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | f924dd96f7aefd19 | 2026-11-16 10:52:01 from epoch 79 on NVIDIA RTX A4000 | 7.42 | 89 |
| Gate fixed at 1 | 432 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | f924dd96f7aefd19 | 2026-11-17 07:51:04 from epoch 79 on NVIDIA RTX A4000 | 7.42 | 89 |
| Gate fixed at 1 | 543 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | f924dd96f7aefd19 | 2026-11-18 03:52:09 from epoch 79 on NVIDIA RTX A4000 | 7.42 | 89 |
| Gate only | 101 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 131dbd9447481a4c | 2026-11-15 02:35:57 from epoch 78 on NVIDIA RTX A4000 | 7.45 | 89 |
| Gate only | 202 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 131dbd9447481a4c | 2026-11-15 23:34:29 from epoch 78 on NVIDIA RTX A4000 | 7.47 | 89 |
| Gate only | 323 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 131dbd9447481a4c | 2026-11-16 18:19:33 from epoch 78 on NVIDIA RTX A4000 | 7.47 | 89 |
| Gate only | 432 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 131dbd9447481a4c | 2026-11-17 15:18:36 from epoch 78 on NVIDIA RTX A4000 | 7.48 | 89 |
| Gate only | 543 | NVIDIA RTX A4000 | 2.11.0+cu128 | 12.8 | 2.8.0.post1 | 1.3.6 | 3.11.17 | Linux-7.0.0-42-generic-x86_64-with-glibc2.43 | 2 | pairhgt-confirmatory-v2.0 | v2_test_once | 131dbd9447481a4c | 2026-11-18 05:27:10 from epoch 78 on NVIDIA RTX A4000 | 7.48 | 89 |

Execution settings (identical in all runs): ["{\"gpu_mem_fraction\": 0.92, \"num_workers\": 2, \"pair_cell_budget\": 1000000}"]. EMA decay: [0.9995]. Total GPU time of the 20 runs (sum of all epoch times, training and validation; the final test passes, start-up and the debug runs are not included): **141.9 h**.

## Frozen settings (prereg.json)

| Setting | GPS + EMA | PairHGT | Gate fixed at 1 | Gate only |
|---|---|---|---|---|
| attn_dropout | 0.5 | 0.5 | 0.5 | 0.5 |
| base_lr | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| batch_size | 512 | 512 | 512 | 512 |
| clip_grad_norm | 1.0 | 1.0 | 1.0 | 1.0 |
| dataset | ogbg-molpcba | ogbg-molpcba | ogbg-molpcba | ogbg-molpcba |
| dim_hidden | 384 | 384 | 384 | 384 |
| dropout | 0.2 | 0.2 | 0.2 | 0.2 |
| layers | 5 | 5 | 5 | 5 |
| max_epoch | 100 | 100 | 100 | 100 |
| n_heads | 4 | 4 | 4 | 4 |
| num_tasks | 128 | 128 | 128 | 128 |
| pair_bias | False | True | True | False |
| pair_cell_budget | 1000000 | 1000000 | 1000000 | 1000000 |
| pair_channel | False | True | True | True |
| pair_dim | 16 | 16 | 16 | 16 |
| pair_dropout | 0.1 | 0.1 | 0.1 | 0.1 |
| rwse_dim | 20 | 20 | 20 | 20 |
| rwse_steps | 16 | 16 | 16 | 16 |
| spd_max | 7 | 7 | 7 | 7 |
| triplet_heads | 4 | 4 | 4 | 4 |
| triplet_layers | [] | [] | [] | [] |
| value_gate | False | True | False | True |
| variant | gps | triag | triag | triag |
| warmup_epochs | 5 | 5 | 5 | 5 |
| weight_decay | 1e-05 | 1e-05 | 1e-05 | 1e-05 |

| Arm | Config hash | Notebook | Protocol | Epochs | EMA decay | Seeds | Written | Amendments |
|---|---|---|---|---|---|---|---|---|
| GPS + EMA | 03eeeb0655c2d504 | pairhgt-confirmatory-v2.0 | v2_test_once | 100 | 0.9995 | 101, 202, 323, 432, 543 | 2026-11-10 13:36:57 | 0 |
| PairHGT | 9171049c2c7acf57 | pairhgt-confirmatory-v2.0 | v2_test_once | 100 | 0.9995 | 101, 202, 323, 432, 543 | 2026-11-10 18:34:31 | 0 |
| Gate fixed at 1 | f924dd96f7aefd19 | pairhgt-confirmatory-v2.0 | v2_test_once | 100 | 0.9995 | 101, 202, 323, 432, 543 | 2026-11-13 23:36:22 | 0 |
| Gate only | 131dbd9447481a4c | pairhgt-confirmatory-v2.0 | v2_test_once | 100 | 0.9995 | 101, 202, 323, 432, 543 | 2026-11-14 13:19:54 | 0 |

Checkpoint rule (all arms): best validation AP (strict improvement, first epoch on ties); raw and EMA weights each use their own validation curve. The ablation margin (0.002) is defined in the notebook's settings cell (`ABLATION_RULE_MARGIN`), not in prereg.json.

Data split (scaffold, from the OGB split files): train 350,343, validation 43,793, test 43,793 molecules.

## Operating conditions during the runs

Not stored in the run files; reconstructed from the lab rotation's logs (rotation.log, gpu_cooler.log) and the GPU settings script. They can change the epoch times. They do not change what is computed (same code, settings and data); note that GPU results of these runs are not bitwise reproducible in any case, because scatter additions on the GPU are not deterministic.

* Power limit: 140.00 W (the board default) until about 2026-11-10 16:11, then 120 W for the rest of the study (set with `nvidia-smi -pl`, kept across reboots by a boot service). Only GPS + EMA seed 101 is affected: its epochs 1 to 52 ran at the default limit, epoch 53 spans the change, and epochs 54 to 100 ran at 120 W (epoch ends estimated from the prereg.json time and the recorded epoch durations). All other 19 runs ran at 120 W throughout.
* GPU fan: automatic control until 2026-11-10 16:11, fixed at 90 % from 16:11 and at 80 % from 16:14 onwards (all runs except the first 53 epochs of GPS + EMA seed 101).
* Duty-cycle cooler (pauses the training process for a share of each second when the GPU is hot; labrun/gpu_cooler.py): a first version (target 85 C) paused training in 4 logged minutes between 2026-11-10 15:50:58 and 2026-11-10 15:53:59 (4 % to 20 % of each minute), during epochs 46 and 47 of GPS + EMA seed 101 (about 183 s, 211 s; the median epoch of that run took 178 s); from 2026-11-10 16:22:01 the cooler (cap 92 C) ran for the rest of the study and never paused training (0 % in every logged minute).
* Concurrent CPU job: a conformer build for another project (10 worker processes, lower CPU priority) ran from 2026-11-10 13:36:50 to 2026-11-10 22:18:50, during all of GPS + EMA seed 101 and the first part of PairHGT seed 101. It used the CPU only.
* Scheduling: the runs were executed in 6-hour turns by a cron controller, one GPU job at a time (35 notebook turns, interleaved with 13 turns of another project's training). A run that did not finish in its turn was saved and resumed in a later turn from its last completed epoch (see `resumes`): 15 resumes over the 20 runs, none for GPS + EMA. No two GPU jobs ran at the same time, so the recorded epoch times are single-job times.
* GPU temperature (highest per epoch, from `history.max_temp_c`): median of the run medians GPS + EMA 89 C, PairHGT 89 C, Gate fixed at 1 89 C, Gate only 89 C; highest single epoch GPS + EMA 92 C, PairHGT 89 C, Gate fixed at 1 89 C, Gate only 89 C.

## Privacy

user name, host name and home path replaced by <user>, <host>, <home>; GPU serial numbers and UUIDs masked.
