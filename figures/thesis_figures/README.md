# Thesis figures: PairHGT on ogbg-molpcba

Figures, tables, captions and the environment record for Chapter 4 (4 arms x 5 seeds, 100 epochs, protocol v2 "test once").
Everything here is computed from the saved run files; nothing in the run folders, the notebook, prereg.json or the data cache was changed, and no model was trained or evaluated on the test split again.

## Rebuild

Run from this folder with the training environment's Python, in this order. The LaTeX steps (make_architecture, compile_tables, make_manuscript) need Tectonic (here <home>/miniconda3/envs/latex/bin/tectonic, passed with `--tectonic`), and several steps use poppler-utils (pdftoppm, pdfinfo, pdffonts, pdftocairo, pdftotext).

```
python scripts/verify.py --base <base>         # inventory and checks -> verification.md (exit 1 = do not plot)
python scripts/collect_env.py --base <base>    # environment/ (hardware, software, run records, setup_table.tex)
python scripts/collect_env.py --base <base> --setup-table-only   # only environment/setup_table.tex, from the saved environment.json
python scripts/make_architecture.py --base <base>   # F0 from architecture/*.tex (Tectonic), checked against code, config and parameter counts
python scripts/measure_inference.py --base <base>   # optional, GPU alone: inference time (validation split only) -> data/inference_time.json, used by T5
python scripts/make_figures.py --base <base> --no-zip   # report/, slides/, appendix/, data/, tables/, captions.md, contact_sheet.pdf
python scripts/audit.py --base <base>             # independent recomputation of every number -> audit.md, data/audit.json
python scripts/compile_tables.py   # compiles every .tex table with Tectonic (<home>/miniconda3/envs/latex/bin/tectonic) -> tables/compiled/
python scripts/make_manuscript.py   # manuscript/: LaTeX skeleton with every figure and table, compiled with Tectonic, pages checked
python scripts/check_outputs.py     # format check of every file: fonts embedded, 600 dpi at print size, widths, SVG text -> format_check.md
python scripts/make_figures.py --base <base> --zip-only   # the zip, last
```

`<base>` is the folder that holds `checkpoints/gps_conf_*_ep100_molpcba` (here `<home>/thesis/outputs/pairhgt`); without `--base` the scripts search the usual places. verify.py check 5 rebuilds the PairHGT EMA models from the notebook's class definitions (scripts/pair_channel.py, GPU if available, validation molecules only) and also writes the F9 data (data/F9_pair_channel_raw.npz); it is skipped when its result exists (`--rerun-check5` forces it). make_figures.py refuses to run unless verification passed. `--cache DIR` keeps the per-task metrics between runs.

## Figure index

| ID | File (.pdf and .png) | Content |
|---|---|---|
| F0 | report/F0_pairhgt_architecture | architecture of PairHGT: encoders, layer stack, readout; one layer with the pair channel (TikZ, architecture/) |
| F1 | report/F1_validation_curves | validation AP per epoch, GPS + EMA vs PairHGT, raw and EMA weights |
| F2 | report/F2_paired_differences | per-seed paired differences, mean and 95% t-interval, against the three comparators |
| F3 | report/F3_ablation_test_ap | test AP of the four arms with seed lines, raw and EMA |
| F4 | report/F4_training_dynamics | training loss, validation loss and learning rate |
| F5 | report/F5_ema_effect | EMA minus raw validation AP per epoch and test AP per seed |
| F6 | report/F6_roc_pr | ROC and precision-recall curves, micro and macro (exploratory) |
| F7 | report/F7_calibration | reliability diagram and predicted-probability histograms (exploratory) |
| F8 | report/F8_per_task_gain | per-task gain of PairHGT over GPS + EMA (exploratory) |
| F9 | report/F9_pair_channel | mean value gate and attention bias per layer and distance (exploratory) |
| F9b | appendix/F9b_pair_channel_per_head | F9 per head |
| F9c | appendix/F9c_pair_channel_seed_sd | seed-to-seed SD of F9 |
| F10 | report/F10_cost | test AP vs parameters with published points; minutes per epoch |
| F11 | report/F11_power | smallest detectable difference vs number of seeds |
| F12 | appendix/F12a_..., F12b_... | validation curves per seed for all four arms, raw and EMA |
| F13 | not made | no exploratory gps_tune_* runs exist on this machine |

Each figure comes as .pdf (vector, fonts embedded; only the colour bars of the heat maps are embedded as 600-dpi images), .png (600 dpi at print size, rasterised from the PDF) and .svg (vector, text kept as text; in F0's SVG the text is outlines, so edit architecture/F0_pairhgt_architecture.tex instead). format_check.md checks every file. Slide versions of F0 to F11 are in slides/ (same names; PNG at 300 dpi for a 16:9 slide). Every plotted number is in data/<figure>.csv.

## Design

The figures follow the conventions of ICML, ICLR and NeurIPS papers: one encoding per arm in every figure, colour-blind-safe colours that are also told apart by line style and marker, panel letters (a), (b), ..., light grids only where values are read, no titles inside the plots (the caption says what is shown), and text sizes fixed for the printed size.

| Arm | Colour (Okabe and Ito) | Line | Marker |
|---|---|---|---|
| GPS + EMA | #000000 | solid | circle |
| PairHGT | #0072B2 | dashed | square |
| Gate fixed at 1 | #E69F00 | dotted | triangle |
| Gate only | #009E73 | dash-dot | diamond |

* Raw weights: hollow markers; EMA weights: filled markers. Shaded bands are drawn in the colour of their arm.
* Heat maps: sequential values (value gate, seed SD) in light to dark blue (Blues); signed values (attention bias) in purple to orange (PuOr), centred on 0. The number in each cell is printed in black or white, whichever contrasts with the cell.
* F0: gray for the GPS layer, Okabe and Ito blue for the pair channel that only PairHGT has; the ablation markers repeat the green diamond and orange triangle of the plots.
* Text: Times New Roman (as the body text of a Times thesis), 8 pt for labels and 7 pt for ticks and legends in the report figures; 16 to 20 pt on slides. F0 uses TeX Gyre Termes (a Times clone) at the same sizes. Log axes are labelled with powers of ten.
* Size: full width 6.3 in (16.0 cm), half width 3.1 in; F0 is 15.7 cm wide. Include every figure at 100% (no scaling), then the printed text has the sizes above. The PNG files have exactly that size at 600 dpi.
* Editable sources: scripts/make_figures.py and scripts/style.py (plots), architecture/F0_pairhgt_architecture.tex (diagram), data/*.csv (every plotted number), and the .svg files (open in Inkscape or Illustrator; text stays text).

## Tables

T1 per-seed results, T2 mean and SD, T3 paired differences, T4 ablation rule, T5 cost (CSV and LaTeX), T6 per-task metrics (CSV only), and environment/setup_table.tex. The LaTeX tables use booktabs (`\usepackage{booktabs}`): rules only at the top, below the header and at the bottom, no vertical rules, caption above the table, 10 pt. tables/compiled/ holds each table compiled with Tectonic (PDF and PNG preview) and compile_report.md with the width check against a 16 cm text width.

## Manuscript skeleton

manuscript/main.tex places every figure and table in a thesis-like document (A4, 2.5 cm margins, text width 16 cm, Times) with captions, labels and cross-references; manuscript/main.pdf is the compiled result, and manuscript/integration_report.md lists the checks (no undefined reference, no overfull box, every figure at 100%, fonts embedded). To use it in the thesis template, copy the figure environments of manuscript/chapters/*.tex and the \input lines of the tables; the text there is a placeholder.

## For GitHub

The folder is self-contained: unzip it, then commit thesis_figures/ as it is. No file is larger than 5 MB (checked by check_outputs.py), so Git LFS is not needed. Paths, user name and host are replaced by <home>, <user> and <host> in every text file.

## Notes

* F13 (exploratory phase) is not made: there are no `gps_tune_*` run folders on this machine (exploratory/NOTE.md).
* Font: Times New Roman in the plots, embedded in every PDF as TrueType (Type 42); F0: TeX Gyre Termes (newtx), embedded. Times New Roman was installed for this user from Microsoft's core-fonts package (times32.exe) into <home>/.local/share/fonts.
* audit.md: an independent second check (scripts/audit.py shares no code with the figure scripts) recomputes every number of the tables and figure data files from progress.json and the saved logits.
* Test AP is the macro AP over 127 tasks (one task has a single class in the test split); validation AP over 128.
* The paired intervals use full-precision per-seed values; two interval ends differ by 1 in the 4th decimal from the task's table, which was computed from rounded values (verification.md).
* The ablation margin (0.002) is defined in the notebook's settings cell, not in prereg.json (T4 note).
* Operating conditions during the runs (power limit, fan, cooler, concurrent CPU job) are in environment/environment.md; environment/ also holds pip_freeze.txt, conda_list.txt, nvidia_smi.txt and setup_table.tex.
