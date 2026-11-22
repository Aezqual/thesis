"""F0: the PairHGT architecture diagram. Compiles architecture/F0_pairhgt_architecture.tex (TikZ, editable source) and checks that
what it draws is what the model code and the frozen configuration say.

Outputs
  report/F0_pairhgt_architecture.pdf   vector, fonts embedded (as compiled)
  report/F0_pairhgt_architecture.png   600 dpi at the final print size (100%, 15.7 cm wide)
  report/F0_pairhgt_architecture.svg   vector (pdftocairo)
  slides/F0_pairhgt_architecture.png   3600 px wide (12 in at 300 dpi), and the same vector PDF
  data/F0_architecture_check.json, architecture/verification.md

Checks (all must pass, else exit 1 and no output is replaced)
  1. configuration: every number drawn equals prereg.json of the PairHGT arm (layers, widths, heads, buckets, tasks, dropout, ...);
  2. code: every drawn operation is present, in the drawn order, in the class source of the molpcba notebook (read only; the classes
     are extracted with scripts/pair_channel.py, the same extraction that verification check 5 executed);
  3. parameter count: the parameters implied by the drawn dimensions (with OGB's atom and bond feature sizes) reproduce the parameter
     counts recorded in progress.json of all four arms, so the diagram leaves out no parameterised part and gets no size wrong;
  4. drawing: the .tex contains each drawn number in the expected form, and the PDF is at most 16.0 cm wide (A4 text width).

usage: python make_architecture.py [--base BASE] [--tectonic PATH] [--notebook PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = HERE.parent
sys.path.insert(0, str(HERE))
import runs as R  # noqa: E402
import pair_channel as P  # noqa: E402

SRC = TF / "architecture" / "F0_pairhgt_architecture.tex"
NAME = "F0_pairhgt_architecture"
ARMS = ("GPS_ema", "PairHGT", "A_nogate_notrip", "A_gateonly_nobias")


def ogb_dims() -> tuple[list[int], list[int]]:
    try:
        from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
        return list(get_atom_feature_dims()), list(get_bond_feature_dims())
    except Exception:                                   # OGB 1.3 values, used only if the package is missing
        return [119, 5, 12, 12, 10, 6, 6, 2, 2], [5, 6, 2]


def params_from_drawing(cfg: dict, atom_dims: list[int], bond_dims: list[int], pair: bool, gate: bool, bias: bool) -> int:
    """Parameters implied by the drawn blocks. Linear(a, b) = a*b + b; BN and LN = 2 * width; embeddings = rows * width."""
    lin = lambda a, b: a * b + b                        # noqa: E731
    d, pe, steps, L, H, T = cfg["dim_hidden"], cfg["rwse_dim"], cfg["rwse_steps"], cfg["layers"], cfg["n_heads"], cfg["num_tasks"]
    dp, nb = cfg["pair_dim"], cfg["spd_max"] + 2
    n = sum(atom_dims) * (d - pe)                       # AtomEncoder -> 364
    n += 2 * steps + lin(steps, pe)                     # RWSE: BN, linear -> 20
    n += sum(bond_dims) * d                             # BondEncoder -> 384
    gcn = 5 * lin(d, d) + 2 * 2 * d                     # GatedGCN: A, B, C, D, E and two BN
    att = 3 * d * d + 3 * d + lin(d, d)                 # q, k, v (in_proj) and W_O
    norms = 3 * 2 * d                                   # BN after the local branch, after the attention residual, after the FFN
    ffn = lin(d, 2 * d) + lin(2 * d, d)                 # FFN 384-768-384
    n += L * (gcn + att + norms + ffn)
    n += lin(d, T)                                      # linear 384 -> 128
    if pair:
        n += nb * dp + sum(bond_dims) * dp              # embedding of the distance bucket -> 16, BondEncoder -> 16
        per = 2 * dp + lin(H, dp) + 2 * dp + lin(dp, 2 * dp) + lin(2 * dp, dp)   # LN, W_s, LN, FFN_p 16-32-16
        per += lin(dp, H) if bias else 0                # W_b
        per += lin(dp, H) if gate else 0                # W_g
        n += L * per
    return n


# drawn operation -> regular expression in the notebook source; the groups are checked in this order inside their function
CODE_ORDER = {
    "GPSTAModel.embed (panel a)": [
        (r"torch\.cat\(\[self\.atom_encoder\(data\.x\.long\(\)\), self\.rwse_encoder\(self\.rwse_norm\(data\.pestat_RWSE\)\)\], dim=1\)",
         "x(0) = AtomEncoder(atoms) concatenated with linear(BN(RWSE))"),
        (r"e = self\.bond_encoder\(data\.edge_attr\.long\(\)\)", "e(0) = BondEncoder(bonds)"),
        (r"pstate = self\.init_pairs\(plan, data\)", "p(0) from the pair encoders"),
        (r"for layer in self\.layers:\s*\n\s*x, e, pstate = layer\(", "the layers update x, e and p"),
        (r"pooled = global_mean_pool\(x, data\.batch\)", "mean pooling over atoms (x only)"),
    ],
    "GPSTAModel.init_pairs (panel a)": [
        (r"bond = self\.pair_bond\(data\.edge_attr\.long\(\)\)", "BondEncoder -> 16 for the pair channel"),
        (r"p = self\.pair_spd\(shortest_path_buckets\(ch, self\.rc\[\"spd_max\"\]\)\)", "embedding of the shortest-path bucket"),
        (r"p\.index_put\(\(ch\.er, ch\.ecs, ch\.ecd\), bond\[ch\.eid\], accumulate=True\)", "bond embedding added at bonded pairs only"),
    ],
    "PairGPSLayer.forward (panel b)": [
        (r"h_local, e = self\.local_model\(x, edge_index, e\)", "GatedGCN on the bonds; e updated"),
        (r"h_local = self\.norm1_local\(h_local\)", "BN after the local branch"),
        (r"s, v = self\.scores\(hd, p\)", "scores (with pair bias) from x and p"),
        (r"g = self\.gate_proj\(self\.pair_ln\(p\)\)", "value gate from LN(p)"),
        (r"outs\.append\(self\.mix\(s, v, ch\.mask, g\)", "softmax, dropout, gate, weighted sum, W_O"),
        (r"p = p \+ F\.dropout\(self\.logit_proj\(s\.permute\(0, 2, 3, 1\)\), self\.pair_dropout", "score write-back W_s, dropout, residual"),
        (r"p = p \+ F\.dropout\(self\.pair_ff2\(F\.relu\(self\.pair_ff1\(self\.pair_ln2\(p\)\)\)\), self\.pair_dropout", "LN, FFN_p, dropout, residual"),
        (r"new_state\.append\(p \* pm\)", "padded cells set to 0"),
        (r"h_attn = self\.norm1_attn\(h_in1 \+ self\.dropout_attn\(h_attn\)\)", "dropout, residual x, BN after the attention"),
        (r"h = h_local \+ h_attn", "sum of the two branches"),
        (r"h = h \+ self\.ff_dropout2\(self\.ff_linear2\(self\.ff_dropout1\(F\.relu\(self\.ff_linear1\(h\)\)\)\)\)", "FFN with residual"),
        (r"return self\.norm2\(h\), e, new_state", "BN; outputs x, e, p"),
    ],
    "PairGPSLayer.scores (panel b)": [
        (r"s = \(q @ k\.transpose\(-1, -2\)\) / math\.sqrt\(D // H\)", "q_i k_j / sqrt(d_h)"),
        (r"s = s \+ self\.bias_proj\(self\.pair_ln\(p\)\)", "pair bias W_b LN(p) added before the softmax (same LN as the gate)"),
    ],
    "PairGPSLayer.mix (panel b)": [
        (r"a = torch\.softmax\(s\.masked_fill\(", "softmax over j (padded atoms masked)"),
        (r"a = F\.dropout\(a, self\.attn_dropout, self\.training\)", "attention dropout"),
        (r"a = a \* torch\.sigmoid\(gate\)", "value gate multiplies the weights after the softmax, not renormalised"),
        (r"return self\.self_attn\.out_proj\(\(a @ v\)", "weighted sum of v_j, then W_O"),
    ],
    "GatedGCNLayer.forward (panel b)": [
        (r"return x \+ h, e \+ e_new", "GatedGCN keeps its residuals inside and updates e"),
    ],
}
CODE_PRESENT = [
    (r"self\.atom_encoder = AtomEncoder\(dim - pe\)", "AtomEncoder width = 384 - 20 = 364"),
    (r"self\.rwse_norm = nn\.BatchNorm1d\(rc\[\"rwse_steps\"\]\)", "BN on the 16 RWSE steps"),
    (r"self\.rwse_encoder = nn\.Linear\(rc\[\"rwse_steps\"\], pe\)", "linear 16 -> 20"),
    (r"self\.pair_spd = nn\.Embedding\(rc\[\"spd_max\"\] \+ 2, dp\)", "spd_max + 2 buckets (0..7 and >7)"),
    (r"self\.post_mp = nn\.Linear\(dim, rc\[\"num_tasks\"\]\)", "linear 384 -> 128"),
    (r"self\.ff_linear1 = nn\.Linear\(dim, dim \* 2\)", "FFN hidden width 2 x 384"),
    (r"self\.pair_ff1 = nn\.Linear\(pair_dim, 2 \* pair_dim\)", "FFN_p hidden width 2 x 16"),
    (r"self\.logit_proj = nn\.Linear\(heads, pair_dim\)", "W_s: 4 heads -> 16"),
    (r"self\.bias_proj = nn\.Linear\(pair_dim, heads\) if pair_bias else None", "W_b: 16 -> 4, absent in Gate only"),
    (r"self\.gate_proj = nn\.Linear\(pair_dim, heads\)", "W_g: 16 -> 4"),
    (r"nn\.init\.zeros_\(self\.gate_proj\.weight\); nn\.init\.constant_\(self\.gate_proj\.bias, 2\.0\)", "gate starts at sigmoid(2) = 0.88"),
    (r"self\.self_attn = nn\.MultiheadAttention\(dim, heads, dropout=attn_dropout, batch_first=True\)", "multi-head attention, 4 heads"),
]


def function_source(code: str, qual: str) -> str:
    """Source of Class.method (or a function) in the extracted notebook code; the last definition wins, as in the notebook."""
    cls, _, meth = qual.split(" ")[0].partition(".")
    blocks = [m for m in re.finditer(rf"^class {cls}\b.*?(?=^class |\Z)", code, re.S | re.M)]
    if not blocks:
        raise SystemExit(f"class {cls} not found")
    body = blocks[-1].group(0)
    m = re.search(rf"^    def {meth}\(.*?(?=^    def |\Z)", body, re.S | re.M)
    if not m:
        raise SystemExit(f"{qual} not found")
    return m.group(0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--tectonic", default=str(Path.home() / "miniconda3" / "envs" / "latex" / "bin" / "tectonic"))
    ap.add_argument("--notebook")
    a = ap.parse_args()
    base = R.find_base(a.base)
    res = []

    def check(name, ok, detail=""):
        res.append(dict(check=name, passed=bool(ok), detail=str(detail)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)

    # ---- 1. configuration (prereg.json of the PairHGT arm)
    cfg = R.prereg(base, "PairHGT")["frozen"]["config"]
    want = dict(layers=5, dim_hidden=384, n_heads=4, rwse_steps=16, rwse_dim=20, pair_dim=16, spd_max=7, num_tasks=128, triplet_layers=[],
                value_gate=True, pair_bias=True, pair_channel=True)
    for k, v in want.items():
        check(f"config {k} = {v!r} (drawn)", cfg.get(k) == v, f"prereg.json: {cfg.get(k)!r}")
    for arm, (g, b) in {"A_nogate_notrip": (False, True), "A_gateonly_nobias": (True, False), "GPS_ema": (False, False)}.items():
        c2 = R.prereg(base, arm)["frozen"]["config"]
        check(f"config of {R.SHORT[arm]}: value_gate {g}, pair_bias {b} (as the markers say)", (c2.get("value_gate"), c2.get("pair_bias")) == (g, b),
              f"{c2.get('value_gate')}, {c2.get('pair_bias')}")
    # ---- 2. code
    nb = P.find_notebook(base, a.notebook)
    code, code_sha = P.notebook_definitions(nb)
    for qual, steps in CODE_ORDER.items():
        src = function_source(code, qual)
        pos, ok, miss = -1, True, []
        for pat, what in steps:
            m = re.search(pat, src[pos + 1:])
            if not m:
                ok = False
                miss.append(what)
                continue
            pos = pos + 1 + m.start()
        check(f"code order in {qual}: {len(steps)} drawn steps in the drawn order", ok, f"missing or out of order: {miss}" if miss else "")
    for pat, what in CODE_PRESENT:
        check(f"code: {what}", re.search(pat, code) is not None)
    # ---- 3. parameter count implied by the drawing, against progress.json of every arm (all seeds)
    atom_dims, bond_dims = ogb_dims()
    flags = {"GPS_ema": (False, False, False), "PairHGT": (True, True, True), "A_nogate_notrip": (True, False, True), "A_gateonly_nobias": (True, True, False)}
    recorded = {}
    for arm in ARMS:
        ps = set()
        for sd in R.SEEDS:
            pj = base / "checkpoints" / f"gps_conf_{arm}_ep100_molpcba" / f"seed{sd}" / "progress.json"
            ps.add(int(json.loads(pj.read_text())["params"]))
        recorded[arm] = sorted(ps)
        n = params_from_drawing(cfg, atom_dims, bond_dims, *flags[arm])
        check(f"parameters implied by the drawing, {R.SHORT[arm]}: {n:,}", ps == {n}, f"progress.json (5 seeds): {sorted(ps)}")
    # ---- 4. the drawing itself
    tex = SRC.read_text()
    d, pe, dp, L, H, T = cfg["dim_hidden"], cfg["rwse_dim"], cfg["pair_dim"], cfg["layers"], cfg["n_heads"], cfg["num_tasks"]
    drawn = {f"AtomEncoder $\\to$ {d - pe}": "AtomEncoder width", f"BN, linear $\\to$ {pe}": "RWSE encoder width",
             f"RWSE ({cfg['rwse_steps']} steps)": "RWSE steps", f"BondEncoder $\\to$ {d}": "bond width", f"embedding $\\to$ {dp}": "pair width",
             f"BondEncoder $\\to$ {dp}": "pair bond width", f"$\\times\\,{L}$": "number of layers", f"{d}--{2 * d}--{d}": "FFN widths",
             f"{dp}--{2 * dp}--{dp}": "FFN_p widths", f"{d} $\\to$ {T}": "head", f"{T} task logits": "tasks", f"({H} heads, $d_h = {d // H}$)": "heads",
             f"(0--{cfg['spd_max']}, ${{>}}{cfg['spd_max']}$)": "distance buckets"}
    for s_, what in drawn.items():
        check(f"drawing shows {what}: {s_}", s_ in tex)
    ok_all = all(r["passed"] for r in res)
    if not ok_all:
        print("FAIL: outputs not replaced")
        return 1
    # ---- compile and export
    with tempfile.TemporaryDirectory(prefix="f0_") as td:
        td = Path(td)
        shutil.copyfile(SRC, td / SRC.name)
        r = subprocess.run([a.tectonic, "--keep-logs", "--outdir", str(td), str(td / SRC.name)], capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 1
        pdf = td / f"{NAME}.pdf"
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        w_pt, h_pt = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info).groups())
        w_cm, h_cm = w_pt / 72 * 2.54, h_pt / 72 * 2.54
        check(f"PDF width {w_cm:.2f} cm <= 16.0 cm (fits the text width at 100%)", w_cm <= 16.0)
        fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout.splitlines()[2:]
        emb = all(ln.split()[-5] == "yes" for ln in fonts if ln.strip())
        check(f"all {len(fonts)} fonts embedded in the PDF", emb and len(fonts) > 0)
        if not all(r_["passed"] for r_ in res):
            return 1
        for sub in ("report", "slides"):
            (TF / sub).mkdir(exist_ok=True)
        shutil.copyfile(pdf, TF / "report" / f"{NAME}.pdf")
        shutil.copyfile(pdf, TF / "slides" / f"{NAME}.pdf")
        shutil.copyfile(pdf, TF / "architecture" / f"{NAME}.pdf")
        subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf), str(TF / "report" / NAME)], check=True)
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", "3600", "-scale-to-y", "-1", "-singlefile", str(pdf), str(TF / "slides" / NAME)], check=True)
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(TF / "report" / f"{NAME}.svg")], check=True)
    try:                                               # PNG resolution tag (pdftoppm writes none): 600 dpi
        from PIL import Image
        for p, dpi in ((TF / "report" / f"{NAME}.png", 600), (TF / "slides" / f"{NAME}.png", 300)):
            im = Image.open(p)
            im.load()
            im.save(p, dpi=(dpi, dpi))
    except ImportError:
        pass
    out = dict(figure="F0", source=str(SRC.relative_to(TF)), notebook=nb.name, extracted_definitions_sha256=code_sha,
               ogb_atom_feature_dims=atom_dims, ogb_bond_feature_dims=bond_dims, recorded_params=recorded, width_cm=round(w_cm, 2),
               height_cm=round(h_cm, 2), checks=res, all_pass=all(r["passed"] for r in res), written=time.strftime("%Y-%m-%d %H:%M:%S"))
    R.write_text(TF / "data" / "F0_architecture_check.json", json.dumps(out, indent=1))
    L_ = ["# F0 architecture diagram: checks", "",
          f"Source: `architecture/{SRC.name}` (TikZ). Compiled to {w_cm:.2f} x {h_cm:.2f} cm; included at 100% it fits a 16 cm text width. "
          f"Model code: the class definitions of `{nb.name}` (read only; SHA-256 of the extracted code {code_sha[:16]}). "
          "Parameter counts implied by the drawn dimensions are compared with progress.json of all 20 runs.", "",
          "| Check | Result | Detail |", "|---|---|---|", *[f"| {r_['check']} | {'PASS' if r_['passed'] else 'FAIL'} | {r_['detail']} |" for r_ in res], "",
          f"**{sum(r_['passed'] for r_ in res)}/{len(res)} checks passed.**", ""]
    R.write_text(TF / "architecture" / "verification.md", "\n".join(L_))
    print(f"F0: {sum(r_['passed'] for r_ in res)}/{len(res)} checks passed; {w_cm:.2f} x {h_cm:.2f} cm; outputs in report/, slides/, architecture/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
