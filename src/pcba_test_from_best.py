"""Compute ogbg-molpcba test AP from each completed run's best.pt (best-validation epoch).

Read-only on the molbench results tree: all output goes to --out, which must be
outside molbench_results. Runs on CPU unless --device cuda is given.

Note: this bypasses the pipeline's validation-only selection lock
(experiment_lock.json / RELEASE_TEST). The numbers are an early look at test,
not the pipeline's official final test result.

Example:
  conda activate thesis
  python -I src/pcba_test_from_best.py --seeds 28 87 --out outputs/pcba_test_peek
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path("/home/student/thesis")
ROOT = REPO / "outputs/archive/molbench_19_pcba_configA"  # archived config-A experiment
DATASET = "ogbg-molpcba"
MODEL = "g09_triad_refiner"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="2e04d89878f183dd", help="config hash prefix (A = 2e04d89878f183dd)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[28, 87])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads; keep low while training runs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-valid-check", action="store_true",
                        help="skip recomputing validation AP (halves the work)")
    args = parser.parse_args()

    results_root = (ROOT / "molbench_results").resolve()
    out = args.out.resolve()
    if out == results_root or results_root in out.parents:
        sys.exit("--out must be outside molbench_results")
    out.mkdir(parents=True, exist_ok=True)

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must happen before torch is imported
    for var in ("MOLBENCH_RESTORE_REPORT", "MOLBENCH_REQUIRE_RESTORE"):
        os.environ.pop(var, None)  # standalone use; no notebook restore gate
    sys.path.insert(0, str(REPO / "src"))  # byte-identical vendored copy of the package

    import numpy as np
    import torch
    from molbench.common import evaluate, json_read
    from molbench.data import Cache
    from molbench.models import make_model
    from molbench.train import predict, trusted_load

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cache = Cache(REPO / "data/molbench_cache", DATASET)
    rows = []
    for seed in args.seeds:
        run_dir = results_root / DATASET / MODEL / args.config / f"seed_{seed}"
        run = json_read(run_dir / "run.json")
        if json_read(run_dir / "status.json")["status"] != "complete":
            sys.exit(f"seed {seed}: run is not complete")
        state = trusted_load(run_dir / "best.pt")
        if state["cache_sha256"] != cache.meta["cache_sha256"]:
            sys.exit(f"seed {seed}: checkpoint was trained on a different cache")
        model = make_model(run["config"], cache.meta["tasks"]).to(device)
        model.load_state_dict(state["model"])

        row = {"seed": seed, "best_epoch": state["best_epoch"],
               "valid_ap_stored": json_read(run_dir / "valid_metrics.json")["primary"]}
        if not args.skip_valid_check:
            idx = cache.splits["valid"]
            pred = predict(model, cache, idx, run["config"], device)
            row["valid_ap_recomputed"] = evaluate(DATASET, np.asarray(cache.labels[idx]), pred)["primary"]
        idx = cache.splits["test"]
        pred = predict(model, cache, idx, run["config"], device)
        metrics = evaluate(DATASET, np.asarray(cache.labels[idx]), pred)
        row.update(test_ap=metrics["primary"], test_rocauc=metrics["rocauc"])
        np.savez_compressed(out / f"test_predictions_seed_{seed}.npz", dataset_index=idx,
                            y_true=np.asarray(cache.labels[idx], dtype=np.float32), y_pred=pred)
        print(json.dumps(row), flush=True)
        rows.append(row)

    tests = [r["test_ap"] for r in rows]
    summary = {"config": args.config, "device": args.device, "runs": rows,
               "test_ap_mean": statistics.mean(tests),
               "test_ap_std_ddof1": statistics.stdev(tests) if len(tests) > 1 else None}
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("test_ap_mean", "test_ap_std_ddof1")}))


if __name__ == "__main__":
    main()
