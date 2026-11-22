# Manuscript integration check

manuscript/main.tex places every figure and table of the package in a thesis-like document (A4, 2.5 cm margins, text width 16.0 cm, 11 pt Times, captions 10 pt) and is compiled with Tectonic; figures are included at 100%. Written by scripts/make_manuscript.py.

| Check | Result | Detail |
|---|---|---|
| compiles with Tectonic (XeTeX) | PASS |  |
| no undefined reference | PASS |  |
| no multiply defined label | PASS |  |
| no overfull box | PASS |  |
| no float too large | PASS |  |
| no missing glyph | PASS |  |
| no '??' on the pages | PASS |  |
| all 22 figures and tables are referenced in the text | PASS |  |
| each float on the page of its first mention or at most 2 pages later | PASS |  |
| every figure fits the 16.0 cm text width at 100% | PASS | widest 15.89 cm |
| all 48 fonts of main.pdf embedded | PASS |  |
| pages | info | 21 |

## Where each float landed

| Label | Number | Page of the float | Page of the first mention |
|---|---|---|---|
| fig:F0 | 3.1 | 4 | 3 |
| fig:F1 | 4.1 | 6 | 6 |
| fig:F2 | 4.2 | 7 | 6 |
| fig:F3 | 4.3 | 10 | 9 |
| fig:F4 | 4.4 | 11 | 10 |
| fig:F5 | 4.5 | 11 | 10 |
| fig:F6 | 4.6 | 13 | 12 |
| fig:F7 | 4.7 | 14 | 13 |
| fig:F8 | 4.8 | 15 | 14 |
| fig:F9 | 4.9 | 16 | 15 |
| fig:F9b | A.3 | 20 | 18 |
| fig:F9c | A.4 | 20 | 18 |
| fig:F10 | 4.10 | 17 | 16 |
| fig:F11 | 4.11 | 17 | 16 |
| fig:F12a | A.1 | 19 | 18 |
| fig:F12b | A.2 | 19 | 18 |
| tab:t1_per_seed | 4.2 | 6 | 6 |
| tab:t2_mean_sd | 4.3 | 7 | 6 |
| tab:t3_paired | 4.4 | 8 | 6 |
| tab:t4_ablation_rule | 4.5 | 9 | 9 |
| tab:t5_cost | 4.6 | 16 | 16 |
| tab:setup | 4.1 | 5 | 5 |

## Figure widths at 100%

| Figure | Width (cm) |
|---|---|
| F0 | 15.72 |
| F1 | 15.46 |
| F2 | 15.71 |
| F3 | 15.46 |
| F4 | 15.44 |
| F5 | 15.44 |
| F6 | 15.45 |
| F7 | 15.49 |
| F8 | 15.44 |
| F9 | 15.47 |
| F9b | 15.89 |
| F9c | 15.46 |
| F10 | 14.19 |
| F11 | 7.32 |
| F12a | 15.46 |
| F12b | 15.46 |

**All checks passed.** Page images: manuscript/pages/.
