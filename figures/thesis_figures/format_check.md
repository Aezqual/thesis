# Format check of the figure files

Written 2026-11-22 15:06 by `scripts/check_outputs.py`. Numbers are checked by audit.py (audit.md); this file checks the files themselves.

| File | PDF size (cm) | Fonts (all embedded) | Raster images in the PDF | PNG (px @ dpi) | SVG | Smallest text (pt) | Result |
|---|---|---|---|---|---|---|---|
| report/F0_pairhgt_architecture | 15.72 x 13.14 | NewTXMI5, NewTXMI7, TeXGyreTermesX-Bold, TeXGyreTermesX-Regular, txexs, txmiaX, txsys | 0 | 3714 x 3105 @ 600 | text as outlines; edit architecture/F0_pairhgt_architecture.tex | 6.5 | PASS |
| report/F1_validation_curves | 15.46 x 5.80 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3651 x 1372 @ 600 | text as text (37 text elements) | 7.0 | PASS |
| report/F2_paired_differences | 15.71 x 4.51 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3711 x 1066 @ 600 | text as text (24 text elements) | 7.0 | PASS |
| report/F3_ablation_test_ap | 15.46 x 6.06 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3652 x 1431 @ 600 | text as text (33 text elements) | 7.0 | PASS |
| report/F4_training_dynamics | 15.44 x 11.15 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3648 x 2635 @ 600 | text as text (25 text elements) | 7.0 | PASS |
| report/F5_ema_effect | 15.44 x 5.80 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3647 x 1372 @ 600 | text as text (38 text elements) | 7.0 | PASS |
| report/F6_roc_pr | 15.45 x 12.16 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3651 x 2873 @ 600 | text as text (74 text elements) | 7.0 | PASS |
| report/F7_calibration | 15.49 x 5.31 | STIXGeneral-Regular, TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3659 x 1256 @ 600 | text as text (40 text elements) | 7.0 (exponents 4.9) | PASS |
| report/F8_per_task_gain | 15.44 x 6.08 | STIXGeneral-Regular, TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3648 x 1436 @ 600 | text as text (31 text elements) | 7.0 (exponents 4.9) | PASS |
| report/F9_pair_channel | 15.47 x 5.29 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 2 | 3654 x 1249 @ 600 | text as text (139 text elements) | 7.0 | PASS |
| report/F10_cost | 14.19 x 9.73 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3353 x 2300 @ 600 | text as text (54 text elements) | 6.5 | PASS |
| report/F11_power | 7.32 x 6.09 | TimesNewRomanPSMT | 0 | 1730 x 1439 @ 600 | text as text (21 text elements) | 6.5 | PASS |
| appendix/F9b_pair_channel_per_head | 15.89 x 16.15 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 2 | 3754 x 3816 @ 600 | text as text (445 text elements) | 6.5 | PASS |
| appendix/F9c_pair_channel_seed_sd | 15.46 x 5.29 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 2 | 3653 x 1249 @ 600 | text as text (138 text elements) | 7.0 | PASS |
| appendix/F12a_validation_curves_per_seed_raw | 15.46 x 10.39 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3653 x 2454 @ 600 | text as text (39 text elements) | 7.0 | PASS |
| appendix/F12b_validation_curves_per_seed_ema | 15.46 x 10.39 | TimesNewRomanPS-BoldMT, TimesNewRomanPSMT | 0 | 3653 x 2454 @ 600 | text as text (39 text elements) | 7.0 | PASS |
| slides/F0_pairhgt_architecture | 15.72 x 13.14 | NewTXMI5, NewTXMI7, TeXGyreTermesX-Bold, TeXGyreTermesX-Regular, txexs, txmiaX, txsys | 0 | 3600 x 3010 @ 300 | PDF and PNG only | 12.6 | PASS |
| slides/F1_validation_curves | 29.17 x 12.92 | TimesNewRomanPSMT | 0 | 3446 x 1527 @ 300 | text as text (35 text elements) | 16.0 | PASS |
| slides/F2_paired_differences | 29.25 x 12.92 | TimesNewRomanPSMT | 0 | 3455 x 1527 @ 300 | text as text (21 text elements) | 16.0 | PASS |
| slides/F3_ablation_test_ap | 29.19 x 12.93 | TimesNewRomanPSMT | 0 | 3449 x 1528 @ 300 | text as text (31 text elements) | 16.0 | PASS |
| slides/F4_training_dynamics | 29.18 x 12.92 | TimesNewRomanPSMT | 0 | 3447 x 1527 @ 300 | text as text (31 text elements) | 16.0 | PASS |
| slides/F5_ema_effect | 29.19 x 12.49 | TimesNewRomanPSMT | 0 | 3448 x 1476 @ 300 | text as text (36 text elements) | 16.0 | PASS |
| slides/F6_roc_pr | 29.19 x 12.94 | TimesNewRomanPSMT | 0 | 3448 x 1529 @ 300 | text as text (36 text elements) | 16.0 | PASS |
| slides/F7_calibration | 15.50 x 12.97 | STIXGeneral-Regular, TimesNewRomanPSMT | 0 | 1832 x 1532 @ 300 | text as text (15 text elements) | 16.0 (exponents 11.2) | PASS |
| slides/F8_per_task_gain | 29.19 x 12.92 | TimesNewRomanPSMT | 0 | 3448 x 1527 @ 300 | text as text (18 text elements) | 16.0 | PASS |
| slides/F9_pair_channel | 29.22 x 12.94 | TimesNewRomanPSMT | 2 | 3452 x 1529 @ 300 | text as text (137 text elements) | 13.0 | PASS |
| slides/F10_cost | 27.40 x 14.16 | TimesNewRomanPSMT | 0 | 3237 x 1673 @ 300 | text as text (49 text elements) | 14.0 | PASS |
| slides/F11_power | 20.03 x 12.92 | TimesNewRomanPSMT | 0 | 2367 x 1527 @ 300 | text as text (21 text elements) | 16.0 | PASS |

* Raster images in a PDF: the continuous colour bars of the heat maps (F9, F9b, F9c), embedded at 600 dpi as matplotlib does to avoid seams between the colour steps; the heat-map cells, lines, markers and text are vector.
* PNG: report and appendix at 600 dpi, slides at 300 dpi; the pixel size equals the PDF page at that resolution, so the PNG prints at the size of the figure. F0 on slides: 3600 px wide (12 in at 300 dpi).
* Smallest text: from the SVG of each matplotlib figure (1 unit = 1 pt at print size); F0 from its TikZ source. Exponents of the powers of ten on log axes (F7, F8) are listed apart: they are 70% of the tick-label size, the TeX and mathtext convention.

Tables (tables/compiled/compile_report.md): all fit a 16 cm text width. Manuscript (manuscript/integration_report.md): all checks passed. F0 against code, configuration and parameter counts (architecture/verification.md): 52/52. Largest file: contact_sheet.pdf, 3.45 MB (below 5 MB, so no Git LFS is needed); 185 files.

**All format checks passed.**
