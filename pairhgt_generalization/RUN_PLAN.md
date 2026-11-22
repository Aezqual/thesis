# Run plan: PairHGT generalization (Peptides-func, Peptides-struct, ogbg-molhiv)

Status on 2026-11-22. No full run has been started; the user decides which run to start and when.

## 1. Status per dataset

| Dataset | Verification (tests/output/) | prereg.json (both arms) | Ready to start |
|---|---|---|---|
| Peptides-func | 16/16 PASS (`peptides_func_verification.md`) | written (`prereg/peptides_func/`, config hashes GPS_ema `88c803ae6f150d3a`, PairHGT `b54198b07b05c422`) | yes |
| Peptides-struct | 15/16 PASS; **check 11 FAIL, accepted as a documented exception** by the user on 2026-11-22 (training loss fell 28% / 27% between the first and the last epoch, rule: at least 50%; the rule is unchanged). Evidence: `tests/output/peptides_struct_check11_diagnostic.json` (loss before any update to after the 20 epochs: GPS -54%; the eval-mode loss falls from 8.4 to 0.45). Report: `peptides_struct_verification.md` | written (`prereg/peptides_struct/`, config hashes GPS_ema `ec7c1c1b6f8fd449`, PairHGT `74ab09727852a3b6`; the exception and its evidence are recorded in both files, key `verification`) | yes |
| ogbg-molhiv | 17/17 PASS (`molhiv_verification.md`) | written (`prereg/molhiv/`, config hashes GPS_ema `7b53e24f167e1773`, PairHGT `564c4603a85f49d5`) | yes |

Run the verification of a dataset right before its runs:

```
cd ~/thesis/pairhgt_generalization
python tests/verify_generalization.py --dataset peptides_func      # or molhiv
python tests/verify_generalization.py --dataset peptides_struct --accept-exception 11 \
       --exception-decision "accepted as a documented exception by the user on 2026-11-22"
```

It writes `prereg.json` for both arms only when every check passes (or fails only in a check named with `--accept-exception`; that check still runs, and its FAIL and the evidence are written into the report and both prereg files). Changing any code cell changes `CODE_CELLS_SHA256`, and then an existing `prereg.json` refuses to run. A code change after the verification therefore means: regenerate the notebooks, rerun the verification, and rewrite the prereg files.

## 2. Order

1. **Peptides-func:** `GPS_ema` seeds 101, 202, 323, 432, 543, then `PairHGT` with the same seeds.
2. **Peptides-struct:** the same order.
3. **ogbg-molhiv:** the same order.

Running GPS first gives the GPS sanity line (our GPS against the published number) early. A port problem would then show after a few hours, not after days.

## 3. Measured cost (check 13 on the lab PC, NVIDIA RTX A4000, GPU alone)

| Dataset | Arm | ms per step | s per epoch | Epochs | h per seed | h for 5 seeds |
|---|---|---|---|---|---|---|
| Peptides-func | GPS + EMA | 114 | 11 | 200 | 0.61 | 3.1 |
| Peptides-func | PairHGT | 1,700 | 166 | 200 | 9.24 | 46.2 |
| Peptides-struct | GPS + EMA | 115 | 11 | 200 | 0.62 | 3.1 |
| Peptides-struct | PairHGT | 1,452 | 142 | 200 | 7.87 | 39.4 |
| ogbg-molhiv | GPS + EMA | 44 | 50 | 100 | 1.40 | 7.0 |
| ogbg-molhiv | PairHGT | 98 | 112 | 100 | 3.11 | 15.6 |

- **Total:** Peptides-func needs 49.3 h, Peptides-struct 42.5 h and molhiv 22.5 h for both arms and 5 seeds, so about 114 h in all (all measured).
- **Compared with the estimate:** the estimate in the prompt was 7 to 18 h per Peptides dataset; the measured value is far above it.
- **Why PairHGT is expensive here:** a Peptides batch of 128 graphs has about 3.8 M atom pairs on average (20.4 M in the largest batch), about 10 times a molpcba batch. GPS is small here (width 96, 4 layers), so the pair channel dominates. The largest batches also fit in memory only with recomputation (check 12: `PAIR_CHECKPOINT = True`), and recomputation adds about a third to the pair channel's time.
- **Pair cell budget (memory scheduling only; same values and gradients).** Check 12 chose 2,000,000 for Peptides-func and 1,000,000 for Peptides-struct (the notebooks are set to these). On the same graphs, PairHGT ran at 1,700 ms per step with 2,000,000 and 1,452 ms per step with 1,000,000, about 15% faster. Setting Peptides-func to 1,000,000 as well would save about 7 h over its 5 PairHGT seeds. It changes neither the code hash nor the config hash, but `prereg.json` records the budget under `exec_settings`, so the verification should then be rerun to rewrite it (about 12 min). This is the user's decision; nothing is changed.
- **A possible remedy, not applied:** `torch.compile` fuses the pair channel's many small element-wise kernels. It leaves the maths and the precision unchanged and needs no installation. It would have to be measured, it changes the code hash, and the verification would then have to be rerun.

## 4. Two molhiv runs at once

Measured (check 13b, 100 steps each): both pairs fit in memory.

| Pair | ms per step, alone | ms per step, two at once | Two at once finish |
|---|---|---|---|
| GPS + EMA | 43 | 53 | 1.63x faster than two runs in a row |
| PairHGT | 95 | about 181 | 1.05x faster: no real gain |

Running two GPS seeds at once is therefore worth it; running two PairHGT seeds at once is not. Rule for the cost table: seconds per epoch in the thesis must come from runs that had the GPU alone. If molhiv seeds run in pairs, run seed 101 of each arm alone, and use only those seeds for the cost table.

## 5. How to start a run on the lab PC (headless)

```
cd ~/thesis/pairhgt_generalization
python template/make_notebooks.py --run-copies ~/thesis/outputs/lab_runs/notebooks_gen     # 6 copies, ARM set; code hash unchanged
cd ~/thesis
python src/run_notebook.py outputs/lab_runs/notebooks_gen/PairHGT_peptides_func__GPS_ema.ipynb \
       outputs/lab_runs/notebooks_gen/PairHGT_peptides_func__GPS_ema.out.ipynb \
       outputs/lab_runs/logs/gen_peptides_func_GPS_ema.log --kernel thesis
```

- **One notebook run per arm:** it trains the 5 seeds in turn, evaluates the test split once per seed in `final_test`, and resumes from `last.pt` after a power cut or a restart. The resume path is verified to give bit-identical weights (check 10).
- **Restarting after a reboot:** nothing restarts a run automatically. The molpcba rotation used a cron controller, and a similar line would be needed here.
- **Results:** they land in `~/thesis/outputs/pairhgt/checkpoints/gps_conf_<ARM>_ep<200|100>_<dataset>/seed<k>/`, next to the molpcba folders, which are never touched.
- **Reporting:** run the reporting cells of the dataset's notebook (or the whole notebook with `DEBUG_ONLY = True`). They write the per-seed table, validation curves, manifest, cost table, paired comparison and GPS sanity line to `outputs/confirmatory_<dataset>/`. The cross-dataset table goes to `outputs/confirmatory_all_datasets/`.
