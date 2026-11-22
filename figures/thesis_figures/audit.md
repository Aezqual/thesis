# Independent audit of the figures and tables

Written 2026-11-22 15:06:03 by `scripts/audit.py`, which shares no code with `runs.py`, `make_figures.py` or `verify.py`: every number is recomputed from `progress.json` and the saved logits with numpy, scipy and scikit-learn and compared with the files in `tables/` and `data/`.

**Result: 2642 of 2642 comparisons passed (23,100 values compared).**

## By file or quantity

| Group | Comparisons | Passed | Values | Largest difference |
|---|---|---|---|---|
| recorded | 40 | 40 | 40 | 2.8e-16 |
| final_test | 40 | 40 | 40 | 2.8e-16 |
| re-check | 40 | 40 | 40 | 3.5e-05 |
| npz | 40 | 40 | 40 | 0 |
| raw | 20 | 20 | 20 | 0 |
| EMA | 20 | 20 | 20 | 0 |
| same | 1 | 1 | 1 | 0 |
| test | 1 | 1 | 1 | 0 |
| T1 | 20 | 20 | 120 | 5e-11 |
| T2 | 4 | 4 | 40 | 5e-11 |
| T3 | 13 | 13 | 157 | 5e-10 |
| F2 | 109 | 109 | 163 | 5e-10 |
| T4 | 4 | 4 | 12 | 4.2e-13 |
| T5 | 13 | 13 | 53 | 3.8e-08 |
| F10 | 18 | 18 | 62 | 4.9e-10 |
| T6 | 129 | 129 | 3,329 | 5e-11 |
| F8 | 130 | 130 | 1,279 | 4.9e-11 |
| F1 | 420 | 420 | 3,240 | 5e-11 |
| F12a | 2 | 2 | 2,001 | 5e-11 |
| F12b | 2 | 2 | 2,001 | 5e-11 |
| F3 | 48 | 48 | 72 | 5e-11 |
| F4 | 500 | 500 | 3,400 | 5e-11 |
| F5a | 400 | 400 | 2,400 | 2.8e-11 |
| F5b | 24 | 24 | 28 | 2.5e-12 |
| F11 | 58 | 58 | 175 | 2e-12 |
| F9 | 450 | 450 | 4,050 | 5e-10 |
| F7 | 10 | 10 | 230 | 1.9e-08 |
| captions.md: | 3 | 3 | 3 | 0 |
| README.md: | 3 | 3 | 3 | 0 |
| T1_per_seed_results.tex: | 4 | 4 | 4 | 0 |
| T2_mean_sd.tex: | 4 | 4 | 4 | 0 |
| T3_paired_differences.tex: | 4 | 4 | 4 | 0 |
| T4_ablation_rule.tex: | 3 | 3 | 3 | 0 |
| T5_cost.tex: | 3 | 3 | 3 | 0 |
| setup_table.tex: | 3 | 3 | 3 | 0 |
| captions | 3 | 3 | 3 | 0 |
| captions: | 37 | 37 | 37 | 0 |
| F0 | 4 | 4 | 4 | 0 |
| F12: | 1 | 1 | 1 | 0 |
| exactly | 1 | 1 | 1 | 0 |
| no | 1 | 1 | 1 | 0 |
| inference | 4 | 4 | 4 | 0 |
| figure | 8 | 8 | 8 | 0 |
