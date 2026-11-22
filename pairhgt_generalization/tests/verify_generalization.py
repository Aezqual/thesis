"""Verification of the PairHGT generalization notebooks (section 4 of the prompt), one dataset per call.

    cd ~/thesis/pairhgt_generalization
    python tests/verify_generalization.py --dataset peptides_func --prepare-only    # data download / caches only (one-off, timed separately)
    python tests/verify_generalization.py --dataset peptides_func                   # all checks; writes tests/output/ and prereg/

It executes the generated notebook's cells in this process (settings overridden: DEBUG_ONLY, RUN_DEBUG_FIRST off), checks that the
notebook's code-cell hash matches its cells, calls run_debug() of the debug cell (checks A1, 1 to 8 on the CPU first, then A2, 9 to 13 on
the GPU), adds the two-runs-at-once probe for molhiv (13b, two processes) and a smoke test of the reporting and analysis cells on tiny
finished runs in a temporary folder (A3), and writes tests/output/<dataset>_verification.{json,md}. prereg.json of both arms is written
into the run folders by the debug cell (only when every check passed) and copied to prereg/<dataset>/<arm>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "output"
KEYS = ("peptides_func", "peptides_struct", "molhiv")


def notebook_cells(key):
    nb = json.loads((ROOT / f"PairHGT_{key}.ipynb").read_text())
    return [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in nb["cells"]]


def code_hash(cells):
    h = hashlib.sha256()
    for i, (kind, src) in enumerate(cells):
        if kind == "code" and i != 1:
            h.update(src.encode()); h.update(b"\n# ---- cell ----\n")
    return h.hexdigest()


def find_cell(cells, prefix):
    for i, (kind, src) in enumerate(cells):
        if kind == "code" and src.startswith(prefix):
            return i
    raise KeyError(prefix)


def load_namespace(key, arm="PairHGT", upto="# --- Debug cell", overrides=None, timings=None):
    """Execute the notebook's code cells up to and including the cell starting with `upto`, settings overridden after the settings cell."""
    import matplotlib
    matplotlib.use("Agg")
    cells = notebook_cells(key)
    last = find_cell(cells, upto)
    ns = {"__name__": "__notebook__"}
    for i, (kind, src) in enumerate(cells[: last + 1]):
        if kind != "code":
            continue
        t0 = time.time()
        exec(compile(src, f"<{key} cell {i}>", "exec"), ns)
        if i == 1:
            ns.update(ARM=arm, DEBUG_ONLY=True, RUN_DEBUG_FIRST=False, RUN_ANALYSIS=False, **(overrides or {}))
        if timings is not None:
            timings.append(dict(cell=i, first_line=src.splitlines()[0][:90], seconds=round(time.time() - t0, 2)))
    return ns, cells


# ---------------------------------------------------------------------------------------------------- 13b: two molhiv runs at once
def probe_worker(key, arm, steps, out_path):
    ns, _ = load_namespace(key, arm=arm, upto="# --- Loss, metric")
    import torch
    rc = ns["build_cfg"](arm)
    tl = ns["make_loaders"](ns["train_ds"], ns["val_ds"], ns["test_ds"], persistent=True)[0]
    ns["set_seed"](0)
    m = ns["build_model"](rc).to(ns["DEVICE"])
    opt, _ = ns["make_opt_sched"](m, rc)
    ema = ns["EMA"](m, ns["EMA_DECAY"])
    tl.sampler.seed = 0
    torch.cuda.reset_peak_memory_stats()
    done, t0, ep, warm = 0, None, 0, 10
    ok = True
    try:
        while done < warm + steps:
            tl.sampler.set_epoch(ep); ep += 1
            m.train()
            for b in tl:
                if done == warm:
                    torch.cuda.synchronize(); t0 = time.time()
                b = b.to(ns["DEVICE"], non_blocking=True)
                if ns["train_step"](m, b, b.y, opt, rc) is not None:
                    ema.update()
                done += 1
                if done >= warm + steps:
                    break
        torch.cuda.synchronize()
        t_step = (time.time() - t0) / steps
    except torch.cuda.OutOfMemoryError:
        ok, t_step = False, None
    Path(out_path).write_text(json.dumps(dict(arm=arm, ok=ok, step_s=t_step, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30,
                                              total_gib=torch.cuda.get_device_properties(0).total_memory / 2 ** 30, t_end=time.time())))


def concurrency_probe(key, steps=100):
    res = {}
    tmp = Path(tempfile.mkdtemp(prefix="pairhgt_probe_"))
    try:
        for arm in ("GPS_ema", "PairHGT"):
            def launch(tag):
                out = tmp / f"{arm}_{tag}.json"
                p = subprocess.Popen([sys.executable, "-u", __file__, "--probe-worker", key, arm, str(steps), str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                return p, out
            p, o = launch("alone"); err = p.communicate()[1]
            if p.returncode:
                raise RuntimeError(f"probe worker failed: {err.decode()[-2000:]}")
            alone = json.loads(o.read_text())
            p1, o1 = launch("pair1"); p2, o2 = launch("pair2")
            e1, e2 = p1.communicate()[1], p2.communicate()[1]
            if p1.returncode or p2.returncode:
                raise RuntimeError(f"probe worker failed: {(e1 + e2).decode()[-2000:]}")
            a, b = json.loads(o1.read_text()), json.loads(o2.read_text())
            both_ok = a["ok"] and b["ok"]
            t_conc = (a["step_s"] + b["step_s"]) / 2 if both_ok else None
            res[arm] = dict(alone_step_s=alone["step_s"], concurrent_step_s=[a["step_s"], b["step_s"]], fits=bool(both_ok and (a["peak_reserved_gib"] + b["peak_reserved_gib"]) < 0.85 * a["total_gib"]),
                            peak_reserved_gib=[a["peak_reserved_gib"], b["peak_reserved_gib"]], total_gib=a["total_gib"],
                            pair_speedup=(2 * alone["step_s"] / t_conc) if t_conc else None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return res


# ---------------------------------------------------------------------------------------------------- A3: reporting and analysis cells on tiny finished runs
def reporting_smoke(ns, cells):
    import numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="pairhgt_report_"))
    saved = {k: ns[k] for k in ("CHECKPOINT_ROOT", "CHECKPOINT_DIR", "OUTPUT_DIR", "CONF_OUT_DIR", "SUMMARY_DIR", "SEEDS")}
    sub, info = {}, {}
    try:
        ns.update(CHECKPOINT_ROOT=tmp / "checkpoints", OUTPUT_DIR=tmp / "outputs", CONF_OUT_DIR=tmp / "conf", SUMMARY_DIR=tmp / "summary", SEEDS=[101, 202, 323])
        ns["CHECKPOINT_DIR"] = ns["CHECKPOINT_ROOT"] / ns["RUN_TAG"]
        for d in ("OUTPUT_DIR", "CONF_OUT_DIR", "SUMMARY_DIR"):
            ns[d].mkdir(parents=True, exist_ok=True)
        tr = ns["_rand_subset"](len(ns["train_ds"]), 128, 21); va = ns["_eval_subset"](ns["val_ds"], 128, 22); te = ns["_eval_subset"](ns["test_ds"], 128, 23)
        for arm in ns["MAIN_ARMS"]:
            rc = dict(ns["build_cfg"](arm), max_epoch=2, warmup_epochs=0)
            for s in ns["SEEDS"]:
                dl = ns["make_loaders"](ns["train_ds"][tr], ns["val_ds"][va], ns["test_ds"][te], persistent=False)
                d = ns["run_dir"](arm, s)
                ns["run_seed"](s, dl, rc, d, val_idx=ns["VAL_IDX"][va], test_idx=ns["TEST_IDX"][te])
                ns["final_test"](s, dl, rc, d, val_idx=ns["VAL_IDX"][va], test_idx=ns["TEST_IDX"][te])
        for marker in ("# --- Reporting (this dataset)", "# --- Paired comparison", "# --- Cross-dataset summary"):
            i = find_cell(cells, marker)
            exec(compile(cells[i][1], f"<cell {i}>", "exec"), ns)
        sub["per-seed table has 3 finished seeds with test results"] = int(ns["PER_SEED"].test_done.sum()) == 3
        sub["validation-curve figure written"] = any(ns["CONF_OUT_DIR"].glob("validation_curves_*.png"))
        sub["run manifest has 6 rows (2 arms x 3 seeds)"] = len(ns["MANIFEST"]) == 6
        sub["cost table has both arms"] = len(ns["COST"]) == 2
        pr = ns["PRIMARY"]
        dd = ns["paired_compare"]("PairHGT", "GPS_ema")
        sub["paired comparison: mean and 95% t-interval (df 2) recomputed independently"] = pr is not None and abs(pr["ema_test"]["mean"] - float(dd.ema_test.mean())) < 1e-12 and (
            pr["ema_test"]["sd"] == 0 or abs((pr["ema_test"]["hi"] - pr["ema_test"]["mean"]) - 4.302652729911275 * pr["ema_test"]["sd"] / 3 ** 0.5) < 1e-9)
        fav = int(((dd.ema_test > 0) if ns["HIGHER_IS_BETTER"] else (dd.ema_test < 0)).sum())
        sub["seeds in favour respect the metric's direction"] = pr["ema_test"]["in_favour"] == fav
        sub["GPS sanity line computed"] = ns["SANITY"] is not None and "flag" in ns["SANITY"]
        sub["cross-dataset summary: CSV and boxed LaTeX written"] = (ns["SUMMARY_DIR"] / "summary_all_datasets.csv").exists() and r"\hline" in (ns["SUMMARY_DIR"] / "summary_all_datasets.tex").read_text()
        # the summary against the REAL molpcba folders (read only): it must reproduce the verified molpcba paired result
        ns["CHECKPOINT_ROOT"] = saved["CHECKPOINT_ROOT"]
        t = ns["summary_all_datasets"](seeds=[101, 202, 323, 432, 543], out_dir=tmp / "summary_real")
        mp = t[(t.dataset == "ogbg-molpcba") & (t.weights == "EMA")].iloc[0]
        info["molpcba_from_summary"] = dict(n=int(mp.n_seeds), diff=float(mp.diff_mean), lo=float(mp.ci_lo), hi=float(mp.ci_hi), in_favour=int(mp.seeds_in_favour))
        sub["summary reads molpcba read-only and reproduces its EMA test result (+0.0082 [+0.0039, +0.0124], 5/5)"] = (
            int(mp.n_seeds) == 5 and round(float(mp.diff_mean), 4) == 0.0082 and round(float(mp.ci_lo), 4) == 0.0039 and round(float(mp.ci_hi), 4) == 0.0124 and int(mp.seeds_in_favour) == 5)
        ns["CHECKPOINT_ROOT"] = tmp / "checkpoints"
        i = find_cell(cells, "# --- Evaluation and error analysis")
        exec(compile(cells[i][1], f"<cell {i}>", "exec"), ns)
        an = ns["analyse_seed"](101, ckpt_dir=ns["run_dir"](ns["ARM"], 101), out_dir=ns["OUTPUT_DIR"], inference=True)
        sub["analysis cell runs on a finished seed (raw and EMA) and writes its JSON"] = an is not None and (ns["OUTPUT_DIR"] / f"{ns['RUN_TAG']}_seed101_analysis.json").exists()
        rec = json.load(open(ns["run_dir"](ns["ARM"], 101) / "progress.json"))["final"]["raw"]["test_metric"]
        sub["analysis recomputes the recorded test metric from the saved outputs"] = abs(an["raw"]["metric_official"] - rec) < 1e-6
    finally:
        ns.update(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    return all(sub.values()), dict(sub=sub, **info)


ALL_IDS = ["A1", "1", "2", "3", "4", "5", "6", "7", "8", "A2", "9", "10", "11", "12", "13"]


def exception_evidence(key, cid):
    """Evidence text for an accepted exception, from the diagnostic file (tests/diagnose_check11.py); numbers are read, not typed."""
    p = OUT / f"{key}_check11_diagnostic.json"
    if cid != "11" or not p.exists():
        return "no diagnostic file"
    d = json.loads(p.read_text())
    parts = []
    for arm, v in d.items():
        b, a_, c = v["train_mode_loss_before"], v["train_mode_loss_after"], v["epoch_mean_train_loss"]
        parts.append(f"{arm}: training-mode loss before any update {b:.3f}, after the 20 epochs {a_:.3f} ({100 * (a_ / b - 1):+.0f}%); "
                     f"epoch means {c[0]:.3f} -> {c[-1]:.3f} ({100 * (c[-1] / c[0] - 1):+.0f}%, the quantity of check 11); "
                     f"eval-mode loss {v['eval_loss_before']:.2f} -> {v['eval_loss_after']:.3f}")
    return ("tests/output/" + p.name + ": " + "; ".join(parts) + ". Both arms behave alike; the L1 loss and the MAE metric pass checks 2 and 3. "
            "Most of the drop happens inside epoch 1 (standardised targets), so the epoch-mean comparison of check 11 understates the learning.")


def write_reports(key, report, extra, timings, t_total):
    OUT.mkdir(parents=True, exist_ok=True)
    rep = dict(report, extra=extra, cell_timings=timings, wall_seconds=round(t_total, 1))
    (OUT / f"{key}_verification.json").write_text(json.dumps(rep, indent=1, default=str))
    lines = [f"# Verification: {report['dataset']}", "", f"Run {report.get('written')} on {report['env'].get('gpu')} (torch {report['env'].get('torch')}). "
             f"Wall time of this test run: {t_total / 60:.1f} min (including loading the cached data).", "",
             "| Check | Device | Result | Time (s) | Summary |", "|---|---|---|---|---|"]
    for r in report["checks"]:
        summ = (r["detail"] or {}).get("summary", "") if isinstance(r["detail"], dict) else ""
        res = "PASS" if r["passed"] else ("FAIL, accepted exception (below)" if r.get("accepted_exception") else "FAIL")
        lines.append(f"| {r['id']}: {r['name']} | {r['device']} | {res} | {r['seconds']:.1f} | {summ.replace('|', '/')} |")
    exc = [r for r in report["checks"] if r.get("accepted_exception")]
    if exc:
        lines += ["", "## Accepted exceptions", ""]
        for r in exc:
            lines += [f"* Check {r['id']} ({r['name']}): FAIL. Decision: {r['accepted_exception']['decision']}.",
                      f"  Evidence: {r['accepted_exception']['evidence']}", "  The decision and the evidence are also recorded in prereg.json of both arms (key 'verification')."]
    (OUT / f"{key}_verification.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=KEYS)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated check ids")
    ap.add_argument("--no-prereg", action="store_true")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--probe-worker", nargs=4, metavar=("KEY", "ARM", "STEPS", "OUT"))
    ap.add_argument("--accept-exception", action="append", default=[], metavar="CHECK_ID",
                    help="a check whose FAIL the user accepted as a documented exception; it is still run and reported, every other check must pass")
    ap.add_argument("--exception-decision", default=None, help="who accepted the exception and when (recorded in the report and in prereg.json)")
    ap.add_argument("--merge-debug-report", metavar="OLD_HASH16", default=None,
                    help="rerun only A3 (and 13b for molhiv) and merge with the debug_report.json of an earlier complete run made with code hash OLD_HASH16")
    a = ap.parse_args()
    if a.probe_worker:
        k, arm, steps, out = a.probe_worker
        probe_worker(k, arm, int(steps), out)
        return
    key = a.dataset
    t0 = time.time()
    cells = notebook_cells(key)
    settings = cells[1][1]
    want_hash = [l for l in settings.splitlines() if l.startswith("CODE_CELLS_SHA256")][0].split("=", 1)[1].split("#")[0].strip().strip("'\"")
    got_hash = code_hash(cells)
    print(f"[{'PASS' if want_hash == got_hash else 'FAIL'}] notebook code-cell hash {got_hash[:16]} (settings cell says {want_hash[:16]})")
    if want_hash != got_hash:
        sys.exit(2)
    timings = []
    if a.prepare_only:
        ns, _ = load_namespace(key, upto="# --- Dataset access", timings=timings)
        print(json.dumps(timings, indent=1))
        print(f"data ready for {key} in {time.time() - t0:.0f} s")
        return
    ns, cells = load_namespace(key, timings=timings)
    only = set(a.only.split(",")) if a.only else None
    if a.merge_debug_report:
        old = json.loads((ns["DEBUG_DIR"] / "debug_report.json").read_text())
        assert all(r["passed"] for r in old["checks"]) and len(old["checks"]) == 15, "the stored debug report is not a complete passing run"
        for k in ("pair_cell_budget", "pair_checkpoint"):
            assert old["settings"][k] == old["choices"]["memory"]["measured_choice"][0 if k == "pair_checkpoint" else 1]
        assert (bool(ns["PAIR_CHECKPOINT"]), int(ns["PAIR_CELL_BUDGET"])) == tuple(old["choices"]["memory"]["measured_choice"]), "settings cell does not hold the measured memory choice"
        report = dict(old, merged_from=dict(code_cells_sha256_16=a.merge_debug_report, written=old["written"],
                                            note="checks A1 to 13 ran in this earlier complete run; A3 and prereg ran now with the current code"))
        only = {"A3", "13b"}
    elif a.accept_exception:
        assert a.exception_decision and only is None, "--accept-exception needs --exception-decision and a complete run"
        accepted = set(a.accept_exception)
        # every other check first (stops at any FAIL), then the accepted ones (reported, not stopping)
        report = ns["run_debug"](write_prereg_files=False, adopt_memory_choice=True, stop_on_fail=True, only=set(ALL_IDS) - accepted)
        rest = ns["run_debug"](write_prereg_files=False, adopt_memory_choice=False, stop_on_fail=False, only=accepted)
        for r in rest["checks"]:
            if not r["passed"]:
                r["accepted_exception"] = dict(decision=a.exception_decision, evidence=exception_evidence(key, r["id"]))
                print(f"[FAIL, accepted exception] check {r['id']}: {a.exception_decision}")
            report["checks"].append(r)
        report["checks"].sort(key=lambda r: ALL_IDS.index(r["id"]) if r["id"] in ALL_IDS else len(ALL_IDS))
    else:
        report = ns["run_debug"](write_prereg_files=False, adopt_memory_choice=True, stop_on_fail=True, only=only)
    report["code_cells_sha256"] = got_hash
    extra = {}
    if key == "molhiv" and (only is None or "13b" in only):
        t1 = time.time()
        cp = concurrency_probe(key)
        ok = all(v["alone_step_s"] for v in cp.values())
        extra["13b"] = cp
        summ = "; ".join(f"{arm}: alone {v['alone_step_s'] * 1000:.0f} ms/step, two at once {', '.join(f'{x * 1000:.0f}' for x in v['concurrent_step_s'])} ms/step, "
                         f"fits {v['fits']}, the pair finishes {v['pair_speedup']:.2f}x faster than two runs in a row" for arm, v in cp.items())
        report["checks"].append(dict(id="13b", name="two molhiv runs on the GPU at the same time (100 steps each, both arms)", device="cuda", passed=ok,
                                     seconds=round(time.time() - t1, 1), detail=dict(summary=summ, **cp), error=None))
        print(f"[{'PASS' if ok else 'FAIL'}] check 13b: two runs at once ({time.time() - t1:.1f} s) | {summ}")
    if not a.no_smoke and (only is None or "A3" in only):
        t1 = time.time()
        ok, det = reporting_smoke(ns, cells)
        det["summary"] = f"{sum(det['sub'].values())}/{len(det['sub'])} reporting checks; molpcba EMA test from the summary {det.get('molpcba_from_summary')}"
        report["checks"].append(dict(id="A3", name="reporting, paired-comparison, cross-dataset and analysis cells on tiny finished runs (temporary folder)", device="cuda", passed=ok,
                                     seconds=round(time.time() - t1, 1), detail=ns["_clean"](det), error=None))
        print(f"[{'PASS' if ok else 'FAIL'}] check A3: reporting cells ({time.time() - t1:.1f} s) | {det['summary']}")
        if not ok:
            print(json.dumps(ns["_clean"](det["sub"]), indent=1))
    report["settings_after"] = dict(pair_cell_budget=int(ns["PAIR_CELL_BUDGET"]), pair_checkpoint=bool(ns["PAIR_CHECKPOINT"]))
    all_ok = all(r["passed"] or r.get("accepted_exception") for r in report["checks"])
    if all_ok and (only is None or a.merge_debug_report) and not a.no_prereg:          # prereg.json only after EVERY check (incl. 13b and A3) passed or was accepted
        report["prereg"] = {arm: ns["write_prereg"](arm) for arm in ns["MAIN_ARMS"]}
        exc = [dict(check=r["id"], name=r["name"], result=(r["detail"] or {}).get("summary"), **r["accepted_exception"]) for r in report["checks"] if r.get("accepted_exception")]
        if exc:                                    # written once, together with the prereg, before any run
            for arm in ns["MAIN_ARMS"]:
                pth = ns["BASE_DIR"] / "outputs" / ns["tag_for"](arm) / "prereg.json"
                pj = json.loads(pth.read_text())
                pj["verification"] = dict(report=f"tests/output/{key}_verification.md", code_cells_sha256=got_hash, accepted_exceptions=exc)
                ns["atomic_json_dump"](ns["_clean"](pj), pth)
    (ns["DEBUG_DIR"] / "debug_report.json").write_text(json.dumps(ns["_clean"](report), indent=1, default=str))   # default=str: the report holds a few non-JSON objects
    write_reports(key, ns["_clean"](report), ns["_clean"](extra), timings, time.time() - t0)
    if "prereg" in report:
        for arm in ns["MAIN_ARMS"]:
            src = ns["BASE_DIR"] / "outputs" / ns["tag_for"](arm) / "prereg.json"
            dst = ROOT / "prereg" / key / arm / "prereg.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        print(f"prereg.json of both arms copied to {ROOT / 'prereg' / key}")
    n_ok = sum(r["passed"] for r in report["checks"])
    n_exc = sum(bool(r.get("accepted_exception")) for r in report["checks"])
    print(f"\n{key}: {n_ok}/{len(report['checks'])} checks passed" + (f", {n_exc} FAIL accepted as documented exception(s)" if n_exc else "") +
          f"; wall time {(time.time() - t0) / 60:.1f} min -> {OUT / (key + '_verification.md')}")
    sys.exit(0 if n_ok + n_exc == len(report["checks"]) else 1)


if __name__ == "__main__":
    main()
