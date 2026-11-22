"""Diagnostic for check 11 (learning sanity) on one dataset: same set-up as the check (256 training graphs, batch 8, AdamW lr 1e-3,
20 epochs, same subset and seeds), but it also records the loss before any update and the loss on the same 256 graphs in eval mode
(no dropout, no random LapPE sign flips) before and after training. It does not change the check or its rule.

    python tests/diagnose_check11.py --dataset peptides_struct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_generalization as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=V.KEYS, required=True)
    a = ap.parse_args()
    ns, _ = V.load_namespace(a.dataset)
    import torch
    sel = ns["_rand_subset"](len(ns["train_ds"]), 256, 6)                       # the subset of check 11
    sub = ns["train_ds"][sel]
    out = {}
    for arm in ns["MAIN_ARMS"]:
        rc = dict(ns["build_cfg"](arm), batch_size=8)
        ns["set_seed"](0)
        m = ns["build_model"](rc).to(ns["DEVICE"])
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=rc["weight_decay"])
        tl = ns["make_loaders"](sub, ns["val_ds"][:8], ns["test_ds"][:8], persistent=True, batch_size=8)[0]
        el = ns["make_loaders"](sub, sub, sub, persistent=False, batch_size=64, workers=0)[1]   # the same 256 graphs, in order, for eval-mode loss

        def eval_loss():
            return float(ns["evaluate"](m, el)["loss"])

        def train_mode_loss_no_update():
            m.train(); s, n = 0.0, 0
            with torch.no_grad():
                for b in el:
                    b = b.to(ns["DEVICE"]); s += float(ns["task_loss"](m(b), b.y)) * b.num_graphs; n += b.num_graphs
            return s / n

        r = dict(eval_loss_before=eval_loss(), train_mode_loss_before=train_mode_loss_no_update())
        tl.sampler.seed = 0
        curve = []
        for ep in range(20):
            tl.sampler.set_epoch(ep)
            curve.append(ns["train_epoch"](m, tl, opt, rc)["loss"])
        r.update(epoch_mean_train_loss=curve, eval_loss_after=eval_loss(), train_mode_loss_after=train_mode_loss_no_update())
        r["check11_ratio_last_over_first_epoch"] = curve[-1] / curve[0]
        r["ratio_last_epoch_over_loss_before_training"] = curve[-1] / r["train_mode_loss_before"]
        r["eval_ratio_after_over_before"] = r["eval_loss_after"] / r["eval_loss_before"]
        out[arm] = r
        print(f"{arm}: before training: eval {r['eval_loss_before']:.4f}, train mode {r['train_mode_loss_before']:.4f} | epoch means {curve[0]:.4f} -> {curve[-1]:.4f} "
              f"(check 11 ratio {r['check11_ratio_last_over_first_epoch']:.2f}) | after training: eval {r['eval_loss_after']:.4f} "
              f"(eval ratio {r['eval_ratio_after_over_before']:.2f}), train mode {r['train_mode_loss_after']:.4f}", flush=True)
        del m, opt, tl
    path = V.OUT / f"{a.dataset}_check11_diagnostic.json"
    path.write_text(json.dumps(out, indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
