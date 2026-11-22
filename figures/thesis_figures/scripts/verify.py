"""Run inventory and verification (task section 3). Writes thesis_figures/verification.md and data/verification.json.

Checks, for every run of the 4 arms x 5 seeds:
  1  the selected epoch in `final` is the first argmax of its own validation curve (raw and EMA);
  2  macro AP recomputed from the saved logits with ogb's Evaluator('ogbg-molpcba') equals final[...]['test_ap'] within
     1e-4 (raw and EMA); the same for validation AP from the saved validation logits;
  3  the values match the run table of the task within 5e-5 (it was rounded to 4 decimals), the best raw epochs exactly,
     and the main paired result (mean and 95% t-interval) within 5e-5;
  4  the epoch stored in each npz equals the selected epoch; the checkpoint SHA in `final` matches the file (and the
     epoch stored in the checkpoint);
  5  (F9 only) the rebuilt EMA model of PairHGT reproduces its recorded validation AP within 1e-3: pair_channel.py.
Additional checks: test passes, identical test and validation molecules and labels in every run, no skipped batches or
steps, config hash and seeds as in prereg.json, parameter counts, 100 epochs.

usage: python verify.py --base BASE [--notebook PATH] [--skip-check5 | --rerun-check5]
exit 0 = everything passed, 1 = at least one check failed (do not plot).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runs as R  # noqa: E402

TOL_AP, TOL_TABLE, TOL_CHECK5 = 1e-4, 5e-5 + 1e-12, 1e-3


def mb(p: Path) -> str:
    return f"{p.stat().st_size / 2**20:.1f}"


def inventory(base: Path) -> tuple[list[str], dict]:
    lines, info = [], {}
    tags = sorted(p for p in (base / "checkpoints").iterdir() if p.is_dir())
    tune = [t.name for t in tags if t.name.startswith("gps_tune_")]
    lines += ["## Inventory", "", f"Base folder: `{base}`", "",
              f"Run folders under `checkpoints/`: {len(tags)} ({', '.join(t.name for t in tags)}). "
              f"Exploratory folders (`gps_tune_*`): {len(tune) if tune else 'none on this machine'}.", ""]
    keys_seen = set()
    rows = []
    for tag in tags:
        for sd in sorted(p for p in tag.iterdir() if p.is_dir() and p.name.startswith("seed")):
            pj = sd / "progress.json"
            prog = json.loads(pj.read_text()) if pj.exists() else {}
            keys_seen.add(tuple(prog.keys()))
            fin = prog.get("final") or {}
            gpus = [(prog.get("env") or {}).get("gpu")] + [r.get("gpu") for r in prog.get("resumes", [])]
            shapes = []
            for fn in ("best_preds.npz", "best_ema_preds.npz"):
                if (sd / fn).exists():
                    with np.load(sd / fn) as z:
                        shapes.append(f"{fn.split('_preds')[0]}: val {z['val_logits'].shape[0]}x{z['val_logits'].shape[1]}, "
                                      f"test {z['test_logits'].shape[0]}x{z['test_logits'].shape[1]}" if "test_logits" in z.files else f"{fn}: NO TEST LOGITS")
            fr, fe = fin.get("raw", {}), fin.get("ema", {})
            files = ", ".join(f"{p.name} ({mb(p)} MB)" for p in sorted(sd.iterdir()) if p.is_file())
            rows.append(f"| {tag.name}/{sd.name} | {prog.get('epochs_done')} | "
                        f"{fr.get('epoch_1based')} / {fr.get('val_ap', float('nan')):.4f} / {fr.get('test_ap', float('nan')):.4f} | "
                        f"{fe.get('epoch_1based')} / {fe.get('val_ap', float('nan')):.4f} / {fe.get('test_ap', float('nan')):.4f} | "
                        f"{fin.get('test_passes')} | {', '.join(sorted(set(g for g in gpus if g)))} ({len(prog.get('resumes', []))} resume(s)) | "
                        f"{'; '.join(shapes)} | {files} |")
            info[f"{tag.name}/{sd.name}"] = dict(files=[p.name for p in sorted(sd.iterdir()) if p.is_file()], epochs=prog.get("epochs_done"),
                                                 gpus=sorted(set(g for g in gpus if g)), resumes=prog.get("resumes", []))
    lines += ["| Run folder | Epochs | Raw: epoch / val AP / test AP | EMA: epoch / val AP / test AP | Test passes | GPU recorded | npz arrays (graphs x tasks) | Files |",
              "|---|---|---|---|---|---|---|---|", *rows, ""]
    lines += ["Keys of `progress.json` (identical in every run): " + (", ".join(f"`{k}`" for k in sorted(keys_seen)[0]) if len(keys_seen) == 1 else f"DIFFER between runs: {keys_seen}"),
              "", "Keys of `history`: " + ", ".join(f"`{k}`" for k in R.load_runs(base)[("PairHGT", 101)].hist), ""]
    return lines, dict(runs=info, exploratory=tune, progress_keys_identical=len(keys_seen) == 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--notebook")
    ap.add_argument("--skip-check5", action="store_true")
    ap.add_argument("--rerun-check5", action="store_true")
    a = ap.parse_args()
    base = R.find_base(a.base)
    out = base / "thesis_figures"
    (out / "data").mkdir(parents=True, exist_ok=True)
    runs = R.load_runs(base)
    inv_lines, inv = inventory(base)
    checks = []        # (id, run, what, value, tolerance, pass)

    def add(cid, run, what, value, tol, ok, note=""):
        checks.append(dict(check=cid, run=run, what=what, value=value, tol=tol, ok=bool(ok), note=note))

    missing = [(arm, s) for arm in R.ARMS for s in R.SEEDS if (arm, s) not in runs]
    add("0", "all", "4 arms x 5 seeds present", f"{len(runs)} of 20" + (f", missing {missing}" if missing else ""), "", not missing)
    for (arm, seed), r in sorted(runs.items(), key=lambda kv: (R.ARMS.index(kv[0][0]), kv[0][1])):
        rid = f"{R.SHORT[arm]}, seed {seed}"
        fin = r.prog.get("final") or {}
        for kind, ckey in (("raw", "val_ap"), ("ema", "ema_val_ap")):
            if kind not in fin:
                add("2", rid, f"{kind}: final test result present", "missing", "", False)
                continue
            f = fin[kind]
            v = r.curve(ckey)
            sel = int(np.nanargmax(v))
            ties = int(np.sum(v == np.nanmax(v)))
            add("1", rid, f"{kind}: selected epoch = first argmax of the {ckey} curve", f"final {f['epoch']} (1-based {f['epoch_1based']}), argmax {sel}, ties at max {ties}", "exact",
                sel == f["epoch"] and f["epoch_1based"] == f["epoch"] + 1 and not np.isnan(v).any())
            z = r.preds(kind)
            if "test_logits" not in z:
                add("2", rid, f"{kind}: test logits saved", "MISSING: stop, do not recompute", "", False)
                continue
            t_ap, v_ap = R.ogb_ap(z["test_y"], z["test_logits"]), R.ogb_ap(z["val_y"], z["val_logits"])
            add("2", rid, f"{kind}: test AP from saved logits (OGB Evaluator) vs final", f"{t_ap:.6f} vs {f['test_ap']:.6f} (diff {abs(t_ap - f['test_ap']):.1e})", TOL_AP, abs(t_ap - f["test_ap"]) < TOL_AP)
            add("2", rid, f"{kind}: val AP from saved logits (OGB Evaluator) vs final", f"{v_ap:.6f} vs {f['val_ap']:.6f} (diff {abs(v_ap - f['val_ap']):.1e})", TOL_AP, abs(v_ap - f["val_ap"]) < TOL_AP)
            add("4", rid, f"{kind}: npz epoch = selected epoch", f"{int(z['epoch'])} vs {f['epoch']}", "exact", int(z["epoch"]) == f["epoch"])
            ckf = r.dir / ("best.pt" if kind == "raw" else "best_ema.pt")
            sha = R.sha16(ckf)
            add("4", rid, f"{kind}: SHA-256 (16 hex) of {ckf.name} = final", f"{sha} vs {f['checkpoint_sha256_16']}", "exact", sha == f["checkpoint_sha256_16"])
            import torch
            ck_epoch = int(torch.load(ckf, map_location="cpu", weights_only=False)["epoch"])
            add("4", rid, f"{kind}: epoch stored in {ckf.name} = selected epoch", f"{ck_epoch} vs {f['epoch']}", "exact", ck_epoch == f["epoch"])
        # 3: the task's run table
        i = R.SEEDS.index(seed)
        e = R.EXPECTED[arm]
        for key, val in (("raw_val", fin["raw"]["val_ap"]), ("raw_test", fin["raw"]["test_ap"]), ("ema_test", fin["ema"]["test_ap"])):
            add("3", rid, f"{key} vs run table", f"{val:.6f} vs {e[key][i]:.4f}", "5e-5", abs(val - e[key][i]) <= TOL_TABLE)
        add("3", rid, "best raw epoch (1-based) vs run table", f"{fin['raw']['epoch_1based']} vs {e['raw_epoch'][i]}", "exact", fin["raw"]["epoch_1based"] == e["raw_epoch"][i])
        # additional checks
        add("A", rid, "test passes = 2 (raw and EMA, once each)", f"{fin.get('test_passes')}", "exact", fin.get("test_passes") == 2)
        sk = (fin.get("oom_skipped", 0) or 0) + (fin.get("nonfinite_skipped", 0) or 0) + \
             int(np.nansum(r.curve("oom_skipped"))) + int(np.nansum(r.curve("nonfinite_skipped")))
        add("A", rid, "no skipped batches or steps (OOM, non-finite)", f"{sk}", "0", sk == 0)
        pr = R.prereg(base, arm)
        add("A", rid, "config hash = prereg.json; seeds = prereg.json", f"{r.prog['config_hash']} vs {pr['config_hash']}; {pr['seeds']}", "exact",
            r.prog["config_hash"] == pr["config_hash"] and list(pr["seeds"]) == list(R.SEEDS))
        add("A", rid, "protocol, notebook version, 100 epochs, finished", f"{r.prog['protocol']}, {r.prog['notebook_version']}, {r.prog['epochs_done']}, {r.prog['status']}", "",
            r.prog["protocol"] == "v2_test_once" and r.prog["epochs_done"] == 100 and r.prog["finished"] and all(len(v) == 100 for v in r.hist.values()))
        add("A", rid, "parameter count", f"{r.prog['params']:,} vs {R.PARAMS[arm]:,}", "exact", r.prog["params"] == R.PARAMS[arm])
    # identical molecules and labels everywhere
    ref = runs[("GPS_ema", 101)].preds("ema")
    same = all(np.array_equal(r.preds(k)[x], ref[x]) for r in runs.values() for k in ("raw", "ema") for x in ("test_idx", "val_idx")) and \
        all(np.array_equal(r.preds(k)[x], ref[x], equal_nan=True) for r in runs.values() for k in ("raw", "ema") for x in ("test_y", "val_y"))
    add("B", "all", "same test and validation molecules (indices) and labels in all 40 npz files", "identical" if same else "DIFFER", "exact", same)
    ty = ref["test_y"]
    both = [t for t in range(ty.shape[1]) if np.sum(ty[:, t] == 1) > 0 and np.sum(ty[:, t] == 0) > 0]
    vy = ref["val_y"]
    vboth = [t for t in range(vy.shape[1]) if np.sum(vy[:, t] == 1) > 0 and np.sum(vy[:, t] == 0) > 0]
    add("B", "all", "tasks with both classes (enter the macro AP)", f"test {len(both)} of 128 (excluded: {sorted(set(range(128)) - set(both))}); validation {len(vboth)} of 128", "", True)
    # 3: the main paired result
    # The task's paired table was computed from the per-seed values rounded to 4 decimals. An item that differs only
    # for that reason (the rounded inputs reproduce the task's numbers exactly at 4 decimals) is listed as
    # "accepted (rounding)": full precision is used in the thesis (approved by the user on 2026-11-19). Anything else fails.
    res = R.results_table(runs)
    for key, (m, lo, hi) in R.EXPECTED_PAIRED.items():
        t = R.t_interval(R.paired(res, "PairHGT", "GPS_ema", key))
        tr = R.t_interval(np.array(R.EXPECTED["PairHGT"][key]) - np.array(R.EXPECTED["GPS_ema"][key]))
        exp4 = [round(x, 4) for x in (m, lo, hi)]
        full4 = [round(t[k], 4) for k in ("mean", "lo", "hi")]
        rnd4 = [round(tr[k], 4) for k in ("mean", "lo", "hi")]
        val = (f"full precision {t['mean']:+.5f} [{t['lo']:+.5f}, {t['hi']:+.5f}], i.e. {full4[0]:+.4f} [{full4[1]:+.4f}, {full4[2]:+.4f}]; "
               f"task table {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; from the 4-decimal per-seed inputs {tr['mean']:+.5f} [{tr['lo']:+.5f}, {tr['hi']:+.5f}]")
        if full4 == exp4:
            add("3", "PairHGT minus GPS + EMA", f"{key}: mean and 95% t-interval (df 4)", val, "equal at 4 decimals", True)
        else:
            ok = rnd4 == exp4 and max(abs(t["mean"] - tr["mean"]), abs(t["lo"] - tr["lo"]), abs(t["hi"] - tr["hi"])) < 2e-4
            add("3", "PairHGT minus GPS + EMA", f"{key}: mean and 95% t-interval (df 4)", val, "equal at 4 decimals", ok,
                note=("differs from the task table only through rounding of the inputs (reproduced exactly from the rounded values); "
                      "full precision used, approved by the user on 2026-11-19") if ok else "")
    # 5: F9 model reproduction
    c5 = out / "data" / "check5_ema_reproduction.json"
    if not a.skip_check5 and (a.rerun_check5 or not c5.exists()):
        cmd = [sys.executable, str(Path(__file__).with_name("pair_channel.py")), "--base", str(base)] + (["--notebook", a.notebook] if a.notebook else [])
        print("check 5: running", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=False)
    if c5.exists():
        c = json.loads(c5.read_text())
        for r5 in c["results"]:
            add("5", f"PairHGT, seed {r5['seed']} (EMA)", "rebuilt EMA model: validation AP vs recorded",
                f"{r5['reproduced_val_ap']:.6f} vs {r5['recorded_val_ap']:.6f} (diff {r5['abs_diff']:.1e}; max logit diff vs saved {r5['max_abs_logit_diff_vs_saved']:.1e})",
                TOL_CHECK5, r5["pass"])
    else:
        add("5", "PairHGT (EMA)", "rebuilt EMA model reproduces validation AP", "not run (--skip-check5)", TOL_CHECK5, False)

    all_ok = all(c["ok"] for c in checks)
    by = {}
    for c in checks:
        by.setdefault(c["check"], [0, 0])
        by[c["check"]][0 if c["ok"] else 1] += 1
    names = {"0": "Runs present", "1": "Selected epoch = argmax of own validation curve", "2": "AP recomputed from saved logits (OGB Evaluator)",
             "3": "Values match the run table and the paired result", "4": "npz epoch and checkpoint SHA", "5": "Rebuilt EMA model reproduces validation AP (F9)",
             "A": "Protocol, skips, config hash, parameters (additional)", "B": "Same molecules and labels in every run (additional)"}
    acc = [c for c in checks if c["ok"] and c["note"]]

    def result(c):
        return "**FAIL**" if not c["ok"] else ("accepted (rounding)" if c["note"] else "pass")

    md = ["# Verification of the PairHGT confirmatory runs (ogbg-molpcba)", "",
          f"Written {time.strftime('%Y-%m-%d %H:%M')} by `scripts/verify.py`. Overall: **{'PASS' if all_ok else 'FAIL'}** "
          f"({sum(c['ok'] for c in checks)} of {len(checks)} checks passed"
          + (f"; {len(acc)} of them accepted because they differ from the task table only through rounding, see below" if acc else "") + ").", "",
          *inv_lines,
          "## Summary", "", "| Check | What | Passed | Failed |", "|---|---|---|---|",
          *[f"| {k} | {names[k]} | {v[0]} | {v[1]} |" for k, v in sorted(by.items(), key=lambda kv: "0123456789AB".index(kv[0]))], ""]
    if acc:
        md += ["## Items accepted after review", "",
               "The paired table in the task was computed from the per-seed values rounded to 4 decimals. Recomputed from those "
               "rounded values, it is reproduced exactly; from the full-precision values two interval ends move by 1 in the 4th "
               "decimal. The thesis uses the full-precision values (approved by the user on 2026-11-19).", "",
               "| Run | What | Both versions | Note |", "|---|---|---|---|",
               *[f"| {c['run']} | {c['what']} | {c['value']} | {c['note']} |" for c in acc], ""]
    md += ["## All checks", "", "| Check | Run | What | Value | Tolerance | Result |", "|---|---|---|---|---|---|",
           *[f"| {c['check']} | {c['run']} | {c['what']} | {c['value']} | {c['tol']} | {result(c)} |" for c in checks], ""]
    R.write_text(out / "verification.md", "\n".join(md))
    R.write_text(out / "data" / "verification.json", json.dumps(dict(all_pass=all_ok, summary=by, checks=checks, inventory=inv, written=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, default=str))
    print("\n".join(f"check {k} ({names[k]}): {v[0]} passed, {v[1]} failed" for k, v in sorted(by.items(), key=lambda kv: "0123456789AB".index(kv[0]))))
    print("OVERALL:", "PASS" if all_ok else "FAIL", "->", out / "verification.md")
    if not all_ok:
        for c in checks:
            if not c["ok"]:
                print("FAILED:", c)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
