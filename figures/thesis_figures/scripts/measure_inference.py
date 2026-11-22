"""Inference time of the four molpcba arms (added 2026-11-22; the training runs did not record it separately).

For each arm, the model is rebuilt from the notebook's own class definitions (pair_channel.py helpers) with the frozen configuration
of its prereg.json, and loaded from best.pt of seed 101 (raw weights; the EMA model has the same architecture and cost). Timed on the
VALIDATION split only (43,793 molecules, batch 512 as in the notebook's evaluation, TF32 as in training); the test split is never
read. Three measurements, each after a warm-up pass, median of 3 repeats:
  forward     model forward on batches already on the GPU (pure model time)
  end_to_end  DataLoader collation + transfer + forward (what one validation pass costs without the metric)
  latency     one molecule at a time (batch size 1), 200 molecules after 10 warm-up, median and 95th percentile
As a check, the validation AP of the rebuilt raw model is compared with the recorded raw validation AP of seed 101.

usage: python measure_inference.py --base BASE [--workers 2]   (needs the GPU alone)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_channel as PC  # noqa: E402
import runs as R  # noqa: E402

SEED = 101


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    import torch
    from torch_geometric.loader import DataLoader
    base = R.find_base(a.base)
    out = base / "thesis_figures" / "data"
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    code, code_sha = PC.notebook_definitions(PC.find_notebook(base, None))
    cfg0 = R.prereg(base, "PairHGT")["frozen"]["config"]
    ns = PC.build_namespace(code, base, cfg0)
    loader, val_idx = PC.load_validation(base, ns, cfg0, a.workers)
    runs = R.load_runs(base)
    batches = [b.to(dev) for b in loader]                       # validation batches resident on the GPU (pure forward time)
    n_mol = sum(int(b.num_graphs) for b in batches)
    single = DataLoader(loader.dataset[:210], batch_size=1, shuffle=False, num_workers=0)
    singles = [b.to(dev) for b in single]
    res = {}
    for arm in R.ARMS:
        cfg = R.prereg(base, arm)["frozen"]["config"]
        run = runs[(arm, SEED)]
        ck = torch.load(run.dir / "best.pt", map_location="cpu", weights_only=False)
        assert int(ck["epoch"]) == int(run.final("raw")["epoch"])
        model = ns["build_model"](cfg).to(dev)
        assert ns["count_params"](model) == R.PARAMS[arm]
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            preds = [model(b).float().cpu() for b in batches]   # warm-up pass, also used for the AP check
            fwd = []
            for _ in range(3):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for b in batches:
                    model(b)
                torch.cuda.synchronize(); fwd.append(time.perf_counter() - t0)
            e2e = []
            for rep in range(4):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for b in loader:
                    model(b.to(dev, non_blocking=True))
                torch.cuda.synchronize()
                if rep:                                          # first pass = warm-up (loader workers start)
                    e2e.append(time.perf_counter() - t0)
            lat = []
            for i, b in enumerate(singles):
                torch.cuda.synchronize(); t0 = time.perf_counter(); model(b); torch.cuda.synchronize()
                if i >= 10:
                    lat.append(1000 * (time.perf_counter() - t0))
        y = np.concatenate([b.y.float().cpu().numpy() for b in batches])
        ap_ = R.ogb_ap(y, torch.cat(preds).numpy())
        rec = float(run.final("raw")["val_ap"])
        res[arm] = dict(name=R.NAME[arm], params=R.PARAMS[arm], seed=SEED, epoch_1based=int(run.final("raw")["epoch_1based"]),
                        forward_s_per_pass=float(np.median(fwd)), forward_ms_per_molecule=1000 * float(np.median(fwd)) / n_mol,
                        end_to_end_s_per_pass=float(np.median(e2e)), end_to_end_ms_per_molecule=1000 * float(np.median(e2e)) / n_mol,
                        latency_bs1_ms_median=float(np.median(lat)), latency_bs1_ms_p95=float(np.percentile(lat, 95)),
                        peak_gpu_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, forward_repeats_s=fwd, end_to_end_repeats_s=e2e,
                        val_ap_reproduced=ap_, val_ap_recorded=rec, val_ap_abs_diff=abs(ap_ - rec))
        print(f"{arm:18s} forward {np.median(fwd):6.2f} s/pass ({1000 * np.median(fwd) / n_mol:.3f} ms/molecule) | end-to-end {np.median(e2e):6.2f} s | "
              f"latency bs1 {np.median(lat):.1f} ms | val AP {ap_:.5f} vs recorded {rec:.5f}", flush=True)
        del model
        torch.cuda.empty_cache()
    meta = dict(description=__doc__.split("\n\n")[1].replace("\n", " "), split="validation", molecules=n_mol, batch_size=int(cfg0["batch_size"]),
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__, tf32=True, workers=a.workers, measured=time.strftime("%Y-%m-%d %H:%M:%S"),
                notebook_definitions_sha256=code_sha, all_ap_checks_pass=all(v["val_ap_abs_diff"] < 1e-3 for v in res.values()), arms=res)
    R.write_text(out / "inference_time.json", json.dumps(meta, indent=1))
    print("written", out / "inference_time.json", "| AP checks", "PASS" if meta["all_ap_checks_pass"] else "FAIL")
    return 0 if meta["all_ap_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
