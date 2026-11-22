from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import SEEDS, local_metrics
from .results import comparison_table, load_prediction, aligned


def plot_results(rows, output_dir, make_prediction_plots=True):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = comparison_table(rows)
    if table.empty:
        print("No embedded result summaries or result files found.")
        return table
    table.to_csv(out / "all_configurations.csv", index=False)
    complete = table[table.all_requested_seeds & (table.ablation == "none")]
    selected = complete.sort_values(["valid_mean", "config_sha256"], ascending=[False, True]).groupby(
        ["dataset", "model"]).head(1)
    selected.to_csv(out / "validation_selected_comparison.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    for dataset in sorted(table.dataset.unique()):
        current = selected[selected.dataset == dataset].sort_values("valid_mean", ascending=True)
        if current.empty:
            print(f"{dataset}: no model has all three completed seeds yet.")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(current) * .36)), sharey=True)
        y = np.arange(len(current))
        for axis, split in zip(axes, ("valid", "test")):
            valid = current[f"{split}_mean"].notna()
            axis.barh(y[valid], current.loc[valid, f"{split}_mean"],
                      xerr=current.loc[valid, f"{split}_std"].fillna(0), capsize=3, color="#356E9A")
            axis.set_title("Validation" if split == "valid" else "Final test (if released)")
            axis.set_xlabel(f"{current.metric.iloc[0].upper()} (mean ± sample SD; three seeds)")
            axis.set_xlim(0, 1)
            axis.set_yticks(y, current.model)
        fig.suptitle(f"{dataset} · model order selected using validation only")
        fig.tight_layout()
        fig.savefig(out / f"{dataset}_comparison.png")
        fig.savefig(out / f"{dataset}_comparison.pdf")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, max(4, len(current) * .3)))
        selected_hashes = set(current.config_sha256)
        for i, (_, selected_row) in enumerate(current.iterrows()):
            matches = [r for r in rows if r["dataset"] == dataset and r["model"] == selected_row.model
                       and r["config_sha256"] == selected_row.config_sha256 and r["status"] == "complete"]
            for j, seed in enumerate(SEEDS):
                match = next((r for r in matches if r["seed"] == seed), None)
                if match and match["valid_primary"] is not None:
                    ax.scatter(match["valid_primary"], i + (j - 1) * .12, s=24,
                               label=f"seed {seed}" if i == 0 else None)
        ax.set_yticks(np.arange(len(current)), current.model)
        ax.set(xlabel="Official validation metric", title=f"{dataset} · all requested seeds")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{dataset}_individual_seeds.png")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(current.total_training_hours, current.valid_mean, s=45)
        for _, r in current.iterrows():
            ax.annotate(r.model, (r.total_training_hours, r.valid_mean), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
        ax.set(xlabel="Recorded total training hours for selected configuration (all seeds)",
               ylabel="Mean validation metric", title=f"{dataset} · measured performance / compute")
        fig.tight_layout()
        fig.savefig(out / f"{dataset}_runtime_tradeoff.png")
        plt.close(fig)
        # Real histories only: RF task steps are not neural epochs and are not overlaid as epochs.
        chosen_hashes = set(current.config_sha256)
        histories = [r for r in rows if r["dataset"] == dataset and r["config_sha256"] in chosen_hashes
                     and r.get("history") and "epoch" in r["history"][0]]
        for model in sorted({r["model"] for r in histories}):
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            for r in histories:
                if r["model"] != model:
                    continue
                history = pd.DataFrame(r["history"])
                axes[0].plot(history.epoch, history.loss, label=f"seed {r['seed']}")
                axes[1].plot(history.epoch, history.valid_primary, label=f"seed {r['seed']}")
            axes[0].set(xlabel="Epoch", ylabel="Observed-label training objective")
            axes[1].set(xlabel="Epoch", ylabel="Official validation metric")
            axes[0].legend()
            fig.suptitle(f"{dataset} · {model}")
            fig.tight_layout()
            fig.savefig(out / f"{dataset}_{model}_curves.png")
            plt.close(fig)
        if make_prediction_plots:
            prediction_figures(rows, current.sort_values("valid_mean", ascending=False).head(3), out)
        ablations = table[(table.dataset == dataset) & table.all_requested_seeds & (table.ablation != "none")]
        if not ablations.empty:
            entries = []
            for _, row in ablations.iterrows():
                control = table[(table.dataset == dataset) & (table.model == row.model)
                                & (table.config_sha256 == row.control_config_sha256)
                                & table.all_requested_seeds]
                if len(control):
                    entries.append({"model": row.model, "removed": row.ablation,
                                    "control_valid": control.iloc[0].valid_mean, "ablation_valid": row.valid_mean,
                                    "difference": row.valid_mean - control.iloc[0].valid_mean})
            if entries:
                ab = pd.DataFrame(entries)
                ab.to_csv(out / f"{dataset}_ablation_comparison.csv", index=False)
                fig, ax = plt.subplots(figsize=(9, max(3, len(ab) * .5)))
                ax.barh(ab.model + " / " + ab.removed, ab.difference, color="#9A6044")
                ax.axvline(0, color="black", lw=.8)
                ax.set(xlabel="Mean validation difference: ablation − matched control",
                       title=f"{dataset} · component removals (three seeds)")
                fig.tight_layout()
                fig.savefig(out / f"{dataset}_ablations.png")
                plt.close(fig)
    return table


def prediction_figures(rows, selected, out):
    from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
    for dataset in selected.dataset.unique():
        candidates = []
        for _, row in selected[selected.dataset == dataset].iterrows():
            chosen = [r for r in rows if r["dataset"] == dataset and r["model"] == row.model
                      and r["config_sha256"] == row.config_sha256 and r["status"] == "complete"]
            paths = [Path(r["run_path"]) / "test_predictions.npz" for r in chosen]
            if len(paths) != 3 or not all(p.exists() for p in paths):
                continue
            arrays = [load_prediction(p) for p in paths]
            aligned(arrays)
            candidates.append((row.model, arrays))
        if not candidates:
            print(f"{dataset}: prediction plots need final-test NPZ files from result ZIPs/folders, not only .ipynb summaries.")
            continue
        if dataset == "ogbg-molhiv":
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for model, arrays in candidates:
                y = arrays[0]["y_true"][:, 0]
                p = np.mean([a["y_pred"][:, 0] for a in arrays], axis=0)
                fpr, tpr, _ = roc_curve(y, p)
                precision, recall, _ = precision_recall_curve(y, p)
                axes[0].plot(fpr, tpr, label=f"{model} ({roc_auc_score(y, p):.3f})")
                axes[1].plot(recall, precision, label=f"{model} ({average_precision_score(y, p):.3f})")
            axes[0].plot([0, 1], [0, 1], "--", color="gray")
            axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
            axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
            for ax in axes:
                ax.legend(fontsize=6)
            fig.suptitle("HIV: three-seed prediction ensembles, descriptive only\nCurve scores are NOT mean per-seed leaderboard scores")
            fig.tight_layout()
            fig.savefig(out / "molhiv_prediction_ensemble_roc_pr.png")
            plt.close(fig)
        else:
            values, names = [], []
            for model, arrays in candidates:
                scores = [[t["ap"] if t["ap"] is not None else np.nan
                           for t in local_metrics(a["y_true"], a["y_pred"])["per_task"]] for a in arrays]
                values.append(np.nanmean(scores, axis=0))
                names.append(model)
            fig, ax = plt.subplots(figsize=(15, max(2.5, len(names) * .65)))
            img = ax.imshow(np.asarray(values), aspect="auto", vmin=0, vmax=1, cmap="viridis")
            ax.set_yticks(np.arange(len(names)), names)
            ax.set(xlabel="Assay index (official order, 0–127)",
                   title="MolPCBA: per-assay AP averaged over seeds; no missing label is treated as negative")
            fig.colorbar(img, ax=ax, label="AP")
            fig.tight_layout()
            fig.savefig(out / "molpcba_per_task_ap.png")
            plt.close(fig)
