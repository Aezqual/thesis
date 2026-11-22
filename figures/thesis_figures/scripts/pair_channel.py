"""F9 data and verification check 5: the pair channel of PairHGT (EMA weights), validation molecules only.

For each PairHGT seed the EMA model is rebuilt with the class definitions taken from the notebook source (parsed with
`ast`, executed unchanged) and the configuration frozen in prereg.json, then loaded from best_ema.pt. One pass over
the validation split:
  * check 5: the validation AP of the rebuilt model must reproduce the recorded EMA validation AP within 1e-3
    (the logits are also compared with the saved validation logits of best_ema_preds.npz);
  * F9: forward hooks on every layer's bias_proj and gate_proj capture their outputs (B, N, N, heads) chunk by chunk.
    The chunks are rebuilt with the notebook's own PairPlan on the same batch (deterministic, so identical to the
    model's), the shortest-path buckets with the notebook's shortest_path_buckets, and only real atom pairs are kept
    (padded atoms excluded). Sums per layer x distance bucket x head are accumulated in float64.

Read only: no test molecules, no training, nothing written outside thesis_figures/. OGB is not allowed to prompt for
(or start) a re-download, and the RWSE cache is used only if its key matches; it is never recomputed or rewritten.

usage: python pair_channel.py --base BASE [--notebook PATH] [--device cuda|cpu] [--workers 2]
"""
from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runs as R  # noqa: E402

NEEDED = ["safe_torch_load", "attach_features", "GatedGCNLayer", "GPSLayer", "GPSModel", "Chunk", "PairPlan",
          "shortest_path_buckets", "TripletAgg", "PairGPSLayer", "GPSTAModel", "build_model", "count_params",
          "masked_bce", "eval_ap"]


def find_notebook(base: Path, arg: str | None) -> Path:
    name = "ConfirmatoryPhase-Arm-PairHGT.ipynb"
    cands = [Path(arg).expanduser()] if arg else [base / name, base.parent / name, base.parent.parent / name,
                                                  base.parent.parent / "pairhgt" / name, Path.cwd() / name,
                                                  Path.home() / "thesis" / "pairhgt" / name]
    for c in cands:
        if c.exists():
            return c.resolve()
    raise SystemExit(f"Notebook {name} not found (tried {[str(c) for c in cands]}). Pass --notebook.")


def notebook_definitions(nb_path: Path) -> tuple[str, str]:
    """Source of the needed top-level classes/functions, in notebook order, exactly as written. Returns (source, sha256)."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in NEEDED:
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])   # keep decorators (e.g. @torch.no_grad())
                parts.append("\n".join(lines[start - 1:node.end_lineno]))
    code = "\n\n".join(parts)
    found = {n for n in NEEDED if f"def {n}(" in code or f"class {n}" in code}
    missing = set(NEEDED) - found
    if missing:
        raise SystemExit(f"notebook definitions not found: {sorted(missing)}")
    return code, hashlib.sha256(code.encode()).hexdigest()


def build_namespace(code: str, base: Path, cfg: dict) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
    from sklearn.metrics import average_precision_score
    from torch_geometric.nn import global_add_pool, global_mean_pool
    from torch_geometric.utils import to_dense_batch

    def refuse(*a, **k):
        raise RuntimeError("read-only run: refusing to recompute or rewrite the RWSE cache")

    ns = dict(torch=torch, nn=nn, F=F, math=math, np=np, time=time, Path=Path, AtomEncoder=AtomEncoder,
              BondEncoder=BondEncoder, to_dense_batch=to_dense_batch, global_mean_pool=global_mean_pool,
              global_add_pool=global_add_pool, average_precision_score=average_precision_score,
              CFG=cfg, CACHE_DIR=base / "data" / "cache_gps_repro", CACHE_RWSE=True,
              compute_rwse_all=refuse, safe_torch_save=refuse, BASE_PARAMS_REPRO=R.PARAMS["GPS_ema"])
    exec(compile(code, "<notebook definitions>", "exec"), ns)
    return ns


def load_validation(base: Path, ns: dict, cfg: dict, workers: int):
    import torch
    from ogb.graphproppred import PygGraphPropPredDataset
    from torch_geometric.loader import DataLoader
    try:
        from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
        torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
    except Exception:
        pass
    root = base / "data" / "ogb"
    if not (root / "ogbg_molpcba" / "processed" / "geometric_data_processed.pt").exists():
        raise SystemExit(f"processed dataset not found under {root}: refusing to download (read-only)")

    def no_prompt(*a, **k):
        raise RuntimeError("OGB asked for input (dataset update?): stopped so that nothing is deleted or downloaded")

    old, builtins.input = builtins.input, no_prompt
    try:
        ds = PygGraphPropPredDataset(name="ogbg-molpcba", root=str(root))
    finally:
        builtins.input = old
    split = ds.get_idx_split()
    key = dict(n_nodes=int(ds.slices["x"][-1]), n_edges=int(ds.slices["edge_index"][-1]),
               n_graphs=int(ds.slices["x"].numel() - 1), steps=cfg["rwse_steps"])
    cache = ns["safe_torch_load"](base / "data" / "cache_gps_repro" / "rwse_ogbg_molpcba_k16.pt")
    if cache is None or cache.get("key") != key:
        raise SystemExit("RWSE cache missing or for other data: refusing to recompute it (read-only)")
    del cache
    ns["attach_features"](ds)            # the notebook's own function; it finds the cache and loads it
    val_idx = np.asarray(split["valid"])
    loader = DataLoader(ds[split["valid"]], batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=workers, pin_memory=torch.cuda.is_available())
    return loader, val_idx


def run_seed(seed: int, base: Path, ns: dict, cfg: dict, loader, val_idx, dev) -> dict:
    import torch
    run = R.load_runs(base)[("PairHGT", seed)]
    fe = run.final("ema")
    ck = torch.load(run.dir / "best_ema.pt", map_location="cpu", weights_only=False)
    assert int(ck["epoch"]) == int(fe["epoch"]), "best_ema.pt epoch differs from final['ema']['epoch']"
    model = ns["build_model"](cfg).to(dev)
    n_params = ns["count_params"](model)
    assert n_params == R.PARAMS["PairHGT"], f"rebuilt model has {n_params:,} parameters"
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    L, H, NB, smax = cfg["layers"], cfg["n_heads"], cfg["spd_max"] + 2, cfg["spd_max"]
    acc = {k: torch.zeros(L, NB, H, dtype=torch.float64, device=dev) for k in ("gate", "bias")}
    acc2 = {k: torch.zeros(L, NB, H, dtype=torch.float64, device=dev) for k in ("gate", "bias")}
    cnt = {k: torch.zeros(L, NB, dtype=torch.float64, device=dev) for k in ("gate", "bias")}
    state = dict(chunks=None, spd=None, pm=None, calls=None)

    def hook(layer: int, kind: str):
        def fn(module, inputs, out):
            k = state["calls"][layer][kind]
            state["calls"][layer][kind] += 1
            ch = state["chunks"][k]
            assert tuple(out.shape) == (ch.B, ch.N, ch.N, H), f"hook shape {tuple(out.shape)} vs chunk {(ch.B, ch.N, ch.N, H)}"
            pm = state["pm"][k]
            b = state["spd"][k][pm]
            v = out[pm].double()
            if kind == "gate":
                v = torch.sigmoid(v)                          # the gate is sigmoid(W_g LN(p_ij)), as in PairGPSLayer.mix
            acc[kind][layer].index_add_(0, b, v)
            acc2[kind][layer].index_add_(0, b, v * v)
            cnt[kind][layer].index_add_(0, b, torch.ones_like(b, dtype=torch.float64))
        return fn

    handles = []
    for li, layer in enumerate(model.layers):
        handles.append(layer.bias_proj.register_forward_hook(hook(li, "bias")))
        handles.append(layer.gate_proj.register_forward_hook(hook(li, "gate")))
    logits, ys = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(dev, non_blocking=True)
            plan = ns["PairPlan"](batch.batch, batch.edge_index, cfg["pair_cell_budget"])
            state["chunks"] = plan.chunks
            state["spd"] = [ns["shortest_path_buckets"](ch, smax) for ch in plan.chunks]
            state["pm"] = [ch.mask[:, :, None] & ch.mask[:, None, :] for ch in plan.chunks]
            state["calls"] = [dict(gate=0, bias=0) for _ in range(L)]
            out = model(batch)
            assert all(c["gate"] == c["bias"] == len(plan.chunks) for c in state["calls"]), "hook calls do not match the chunks"
            logits.append(out.float().cpu())
            ys.append(batch.y.float().cpu())
    for h in handles:
        h.remove()
    y_pred, y_true = torch.cat(logits).numpy(), torch.cat(ys).numpy()
    ap_nb = float(ns["eval_ap"](y_true, y_pred))
    saved = run.preds("ema")
    same_y = bool(np.array_equal(np.isnan(saved["val_y"]), np.isnan(y_true)) and np.allclose(np.nan_to_num(saved["val_y"]), np.nan_to_num(y_true)))
    res = dict(seed=seed, epoch_1based=fe["epoch_1based"], recorded_val_ap=fe["val_ap"], recorded_val_ap_recheck=fe["val_ap_recheck"],
               reproduced_val_ap=ap_nb, reproduced_val_ap_ogb=R.ogb_ap(y_true, y_pred), abs_diff=abs(ap_nb - fe["val_ap"]),
               max_abs_logit_diff_vs_saved=float(np.max(np.abs(y_pred - saved["val_logits"]))), labels_match_saved=same_y,
               val_idx_match_saved=bool(np.array_equal(val_idx, saved["val_idx"])), params=n_params, seconds=time.time() - t0)
    res["pass"] = bool(res["abs_diff"] < 1e-3 and same_y and res["val_idx_match_saved"])
    arrays = {f"{k}_sum": acc[k].cpu().numpy() for k in acc} | {f"{k}_sqsum": acc2[k].cpu().numpy() for k in acc2} | \
             {f"{k}_count": cnt[k].cpu().numpy() for k in cnt}
    assert np.array_equal(arrays["gate_count"], arrays["bias_count"])
    return res, arrays


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--notebook")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2 if os.name != "nt" else 0)
    a = ap.parse_args()
    import torch
    base = R.find_base(a.base)
    out = base / "thesis_figures" / "data"
    out.mkdir(parents=True, exist_ok=True)
    nb = find_notebook(base, a.notebook)
    code, code_sha = notebook_definitions(nb)
    cfg = R.prereg(base, "PairHGT")["frozen"]["config"]
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":                      # as in the notebook's training (official GraphGPS main.py)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ns = build_namespace(code, base, cfg)
    loader, val_idx = load_validation(base, ns, cfg, a.workers)
    results, per_seed = [], {}
    for seed in R.SEEDS:
        res, arrays = run_seed(seed, base, ns, cfg, loader, val_idx, dev)
        results.append(res)
        per_seed[seed] = arrays
        print(f"seed {seed}: EMA val AP recorded {res['recorded_val_ap']:.6f}, reproduced {res['reproduced_val_ap']:.6f} "
              f"(|diff| {res['abs_diff']:.2e}; max |logit diff| vs saved {res['max_abs_logit_diff_vs_saved']:.2e}) "
              f"{'PASS' if res['pass'] else 'FAIL'} [{res['seconds']:.0f} s]", flush=True)
    np.savez(out / "F9_pair_channel_raw.npz", seeds=np.array(R.SEEDS),
             **{f"s{s}_{k}": v for s, d in per_seed.items() for k, v in d.items()})
    meta = dict(check=5, description="EMA model of PairHGT rebuilt from the notebook source and best_ema.pt reproduces its recorded validation AP within 1e-3",
                notebook=str(nb), notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest(), extracted_definitions_sha256=code_sha,
                extracted=NEEDED, config=cfg, device=str(dev), gpu=(torch.cuda.get_device_name(0) if dev.type == "cuda" else None),
                tf32=dev.type == "cuda", torch=torch.__version__, distance_buckets="0 = same atom, 1..7 = hops, 8 = more than 7 hops or not connected",
                split="validation only", results=results, all_pass=all(r["pass"] for r in results), written=time.strftime("%Y-%m-%d %H:%M:%S"))
    R.write_text(out / "check5_ema_reproduction.json", json.dumps(meta, indent=1))
    print("check 5:", "PASS" if meta["all_pass"] else "FAIL")
    return 0 if meta["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
