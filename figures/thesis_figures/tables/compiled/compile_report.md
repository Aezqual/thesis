# LaTeX tables: compile and width check

Each table wrapped in `\documentclass[10pt,a4paper]{article}`; compiled with Tectonic. 'Fits' = no `Overfull \hbox` at a text width of 16.0 cm (A4, 2.5 cm margins). 'Narrowest' = the smallest width tried (0.5 cm steps) without an overfull box.

| Table | Computer Modern: fits 16 cm / narrowest | Times: fits 16 cm / narrowest | Note |
|---|---|---|---|
| tables/T1_per_seed_results.tex | yes / 13.0 cm | yes / 12.0 cm |  |
| tables/T2_mean_sd.tex | yes / 16.0 cm | yes / 15.0 cm |  |
| tables/T3_paired_differences.tex | yes / 16.0 cm | yes / 15.0 cm |  |
| tables/T4_ablation_rule.tex | yes / 16.0 cm | yes / 14.5 cm |  |
| tables/T5_cost.tex | yes / 16.0 cm | yes / 13.5 cm |  |
| environment/setup_table.tex | yes / 14.5 cm | yes / 14.5 cm |  |

**All tables fit a 16 cm text width: yes.** Previews (Times, 16 cm): tables/compiled/*.png.
