# --- Cross-dataset summary (summary_all_datasets): reads the run folders of all four datasets (molpcba from its existing folders, READ ONLY) and writes one table,
# CSV and a boxed LaTeX table (lines on every cell, 4 decimals, no colour). Difference = PairHGT minus GPS + EMA on the test metric, per weight type. ---

ALL_DATASETS = [
    dict(dataset="ogbg-molpcba", ds_tag="molpcba", epochs=100, metric="AP", higher=True, published_mean=0.2907, published_sd=0.0028, published_seeds=10, keys=("val_ap", "test_ap")),
    dict(dataset="Peptides-func", ds_tag="peptides_func", epochs=200, metric="AP", higher=True, published_mean=0.6535, published_sd=0.0041, published_seeds=4, keys=("val_metric", "test_metric")),
    dict(dataset="Peptides-struct", ds_tag="peptides_struct", epochs=200, metric="MAE", higher=False, published_mean=0.2500, published_sd=0.0005, published_seeds=4, keys=("val_metric", "test_metric")),
    dict(dataset="ogbg-molhiv", ds_tag="molhiv", epochs=100, metric="ROC-AUC", higher=True, published_mean=0.7880, published_sd=0.0101, published_seeds=10, keys=("val_metric", "test_metric")),
]

def _final_tests(arm, seed, ds):
    """{'raw': test, 'ema': test} from progress.json['final'] of one run (None if the run or its final test is missing). Read only."""
    try:
        p = json.load(open(CHECKPOINT_ROOT / f"gps_conf_{arm}_ep{ds['epochs']}_{ds['ds_tag']}" / f"seed{seed}" / "progress.json"))
    except (OSError, ValueError):
        return None
    f = p.get("final")
    if not f or "raw" not in f or "ema" not in f:
        return None
    return {w: float(f[w][ds["keys"][1]]) for w in ("raw", "ema")}

def _latex_escape(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")

def summary_all_datasets(seeds=None, out_dir=None):
    seeds = SEEDS if seeds is None else seeds
    rows = []
    for ds in ALL_DATASETS:
        for w in ("raw", "ema"):
            got = {arm: {s: _final_tests(arm, s, ds) for s in seeds} for arm in MAIN_ARMS}
            matched = [s for s in seeds if got["GPS_ema"][s] and got["PairHGT"][s]]
            row = dict(dataset=ds["dataset"], metric=ds["metric"], direction=("higher is better" if ds["higher"] else "lower is better"), weights=("EMA" if w == "ema" else "raw"),
                       n_seeds=len(matched))
            if matched:
                g = [got["GPS_ema"][s][w] for s in matched]; p = [got["PairHGT"][s][w] for s in matched]
                d = [b - a for a, b in zip(g, p)]
                n = len(d); m = float(np.mean(d)); sd = sample_sd(d)
                lo = hi = NAN
                if n >= 2 and sd > 0:
                    tq = _st.t.ppf(0.975, n - 1); lo, hi = m - tq * sd / math.sqrt(n), m + tq * sd / math.sqrt(n)
                row.update(gps_mean=float(np.mean(g)), gps_sd=sample_sd(g), pairhgt_mean=float(np.mean(p)), pairhgt_sd=sample_sd(p), diff_mean=m, diff_sd=sd, ci_lo=lo, ci_hi=hi,
                           seeds_in_favour=int(sum((x > 0) if ds["higher"] else (x < 0) for x in d)), diff_in_published_sd=m / ds["published_sd"],
                           published_gps=f"{ds['published_mean']:.4f} ± {ds['published_sd']:.4f} ({ds['published_seeds']} seeds)")
            rows.append(row)
    t = pd.DataFrame(rows)
    od = Path(out_dir or SUMMARY_DIR); od.mkdir(parents=True, exist_ok=True)
    t.to_csv(od / "summary_all_datasets.csv", index=False)
    f4 = lambda x: "n/a" if x is None or x != x else f"{x:.4f}"
    s4 = lambda x: "n/a" if x is None or x != x else f"{x:+.4f}"
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{PairHGT minus GPS + EMA on the test metric, per dataset and weight type (mean over matched seeds; sample SD; 95\% t-interval with df $n-1$). "
             r"For MAE a negative difference favours PairHGT. The last column divides the mean difference by the SD of the published GPS result.}",
             r"\label{tab:summary_all_datasets}",
             r"\begin{tabular}{|l|l|l|l|c|c|c|c|c|c|}", r"\hline",
             r"Dataset & Metric & Direction & Weights & Seeds & GPS + EMA & PairHGT & Difference [95\% CI] & In favour & Diff. / published SD \\", r"\hline"]
    for r in rows:
        if r["n_seeds"]:
            gps = f"{f4(r['gps_mean'])} $\\pm$ {f4(r['gps_sd'])}"; ph = f"{f4(r['pairhgt_mean'])} $\\pm$ {f4(r['pairhgt_sd'])}"
            dif = f"{s4(r['diff_mean'])} [{s4(r['ci_lo'])}, {s4(r['ci_hi'])}]"; fav = f"{r['seeds_in_favour']}/{r['n_seeds']}"; z = f"{r['diff_in_published_sd']:+.2f}"
        else:
            gps = ph = dif = fav = z = "no runs yet"
        lines.append(" & ".join(_latex_escape(x) if "$" not in str(x) else str(x) for x in (r["dataset"], r["metric"], r["direction"], r["weights"], r["n_seeds"], gps, ph, dif, fav, z)) + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    (od / "summary_all_datasets.tex").write_text("\n".join(lines) + "\n")
    show = t[[c for c in ("dataset", "metric", "weights", "n_seeds", "gps_mean", "pairhgt_mean", "diff_mean", "ci_lo", "ci_hi", "seeds_in_favour", "diff_in_published_sd") if c in t.columns]]
    print(show.round(4).to_string(index=False))
    print(f"-> {od / 'summary_all_datasets.csv'} and .tex (molpcba read from {CHECKPOINT_ROOT}, read only)")
    return t

SUMMARY_ALL = summary_all_datasets()
