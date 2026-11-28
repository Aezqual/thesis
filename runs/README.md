# Executed run records

This folder holds the executed Jupyter notebooks and the plain-text run logs of every training run
reported in the capstone report *PairHGT: A Lightweight Pair-Channel Extension of the General,
Powerful, Scalable Graph Transformer (GPS) for Molecular Bioactivity Prediction* (Appendix A of the
report describes the implementation and points here).

GitHub renders `.ipynb` files in place, so the notebooks can be read in the browser without Jupyter.

| Folder | Contents |
| --- | --- |
| `1_molpcba_main_comparison/` | ogbg-molpcba, GPS + EMA and PairHGT, 5 seeds each (report Section 4.1.2) |
| `2_molpcba_ablation/` | ogbg-molpcba, the variants *gate fixed at 1* and *gate only*, 5 seeds each (Section 4.1.4) |
| `3_generalisation/` | Peptides-func, Peptides-struct and ogbg-molhiv, both arms, 5 seeds each (Section 4.1.5) |
| `4_checks/` | unit tests and the cost probe (Sections 3.3.6 and 4.3.1) |
| `5_model_screen/` | the g01-g10 design screen and the two reference baselines at seed 28 (run as scripts; logs, one notebook and two result tables) |
| `6_boundformer/` | the BoundFormer runs at seed 101 (run as scripts; logs only) |
| `logs/` | one plain-text log per run, covering all of its GPU turns; the molpcba files start with `molpcba_` |
| `index.html` | list of every notebook with its seed, epoch range, final test result and start/finish time |
| `README.txt` | the same list as plain text, with one line per notebook |

Notes

* The GPU was used in turns of about six hours, so a run that did not finish in one turn continues in
  the next notebook (`part1`, `part2`, ...), resuming from its saved checkpoint.
* The home folder is written as `~` in these copies; nothing else was changed.
* One gap: Peptides-struct PairHGT seed 543, epochs 103-178, was not saved as a notebook because that
  GPU turn was interrupted. Its log in `logs/` covers all 200 epochs.
* The two Peptides GPS + EMA notebooks had their saved progress-bar widget state removed, which does
  not change any cell or output.
