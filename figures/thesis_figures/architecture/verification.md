# F0 architecture diagram: checks

Source: `architecture/F0_pairhgt_architecture.tex` (TikZ). Compiled to 15.72 x 13.14 cm; included at 100% it fits a 16 cm text width. Model code: the class definitions of `ConfirmatoryPhase-Arm-PairHGT.ipynb` (read only; SHA-256 of the extracted code c74c83fcf3bb7f57). Parameter counts implied by the drawn dimensions are compared with progress.json of all 20 runs.

| Check | Result | Detail |
|---|---|---|
| config layers = 5 (drawn) | PASS | prereg.json: 5 |
| config dim_hidden = 384 (drawn) | PASS | prereg.json: 384 |
| config n_heads = 4 (drawn) | PASS | prereg.json: 4 |
| config rwse_steps = 16 (drawn) | PASS | prereg.json: 16 |
| config rwse_dim = 20 (drawn) | PASS | prereg.json: 20 |
| config pair_dim = 16 (drawn) | PASS | prereg.json: 16 |
| config spd_max = 7 (drawn) | PASS | prereg.json: 7 |
| config num_tasks = 128 (drawn) | PASS | prereg.json: 128 |
| config triplet_layers = [] (drawn) | PASS | prereg.json: [] |
| config value_gate = True (drawn) | PASS | prereg.json: True |
| config pair_bias = True (drawn) | PASS | prereg.json: True |
| config pair_channel = True (drawn) | PASS | prereg.json: True |
| config of Gate fixed at 1: value_gate False, pair_bias True (as the markers say) | PASS | False, True |
| config of Gate only: value_gate True, pair_bias False (as the markers say) | PASS | True, False |
| config of GPS + EMA: value_gate False, pair_bias False (as the markers say) | PASS | False, False |
| code order in GPSTAModel.embed (panel a): 5 drawn steps in the drawn order | PASS |  |
| code order in GPSTAModel.init_pairs (panel a): 3 drawn steps in the drawn order | PASS |  |
| code order in PairGPSLayer.forward (panel b): 12 drawn steps in the drawn order | PASS |  |
| code order in PairGPSLayer.scores (panel b): 2 drawn steps in the drawn order | PASS |  |
| code order in PairGPSLayer.mix (panel b): 4 drawn steps in the drawn order | PASS |  |
| code order in GatedGCNLayer.forward (panel b): 1 drawn steps in the drawn order | PASS |  |
| code: AtomEncoder width = 384 - 20 = 364 | PASS |  |
| code: BN on the 16 RWSE steps | PASS |  |
| code: linear 16 -> 20 | PASS |  |
| code: spd_max + 2 buckets (0..7 and >7) | PASS |  |
| code: linear 384 -> 128 | PASS |  |
| code: FFN hidden width 2 x 384 | PASS |  |
| code: FFN_p hidden width 2 x 16 | PASS |  |
| code: W_s: 4 heads -> 16 | PASS |  |
| code: W_b: 16 -> 4, absent in Gate only | PASS |  |
| code: W_g: 16 -> 4 | PASS |  |
| code: gate starts at sigmoid(2) = 0.88 | PASS |  |
| code: multi-head attention, 4 heads | PASS |  |
| parameters implied by the drawing, GPS + EMA: 9,744,860 | PASS | progress.json (5 seeds): [9744860] |
| parameters implied by the drawing, PairHGT: 9,751,972 | PASS | progress.json (5 seeds): [9751972] |
| parameters implied by the drawing, Gate fixed at 1: 9,751,632 | PASS | progress.json (5 seeds): [9751632] |
| parameters implied by the drawing, Gate only: 9,751,632 | PASS | progress.json (5 seeds): [9751632] |
| drawing shows AtomEncoder width: AtomEncoder $\to$ 364 | PASS |  |
| drawing shows RWSE encoder width: BN, linear $\to$ 20 | PASS |  |
| drawing shows RWSE steps: RWSE (16 steps) | PASS |  |
| drawing shows bond width: BondEncoder $\to$ 384 | PASS |  |
| drawing shows pair width: embedding $\to$ 16 | PASS |  |
| drawing shows pair bond width: BondEncoder $\to$ 16 | PASS |  |
| drawing shows number of layers: $\times\,5$ | PASS |  |
| drawing shows FFN widths: 384--768--384 | PASS |  |
| drawing shows FFN_p widths: 16--32--16 | PASS |  |
| drawing shows head: 384 $\to$ 128 | PASS |  |
| drawing shows tasks: 128 task logits | PASS |  |
| drawing shows heads: (4 heads, $d_h = 96$) | PASS |  |
| drawing shows distance buckets: (0--7, ${>}7$) | PASS |  |
| PDF width 15.72 cm <= 16.0 cm (fits the text width at 100%) | PASS |  |
| all 8 fonts embedded in the PDF | PASS |  |

**52/52 checks passed.**
