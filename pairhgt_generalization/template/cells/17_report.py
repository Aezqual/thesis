# --- Reporting (this dataset): per-seed table, validation curves, run manifest, cost table. Reads progress.json only; the test split is never touched here. ---

def _seed_row(arm, s, epochs=None, ds_tag=None):
    p = read_progress(arm, s, epochs, ds_tag)
    if p is None:
        return None
    h, f = p["history"], p.get("final")
    nz = lambda k: [x for x in _nanify(h.get(k)) if x == x]
    ep_tr, ep_ev = nz("train_seconds"), nz("eval_seconds")
    b, be = p.get("best") or {}, p.get("best_ema") or {}
    return dict(arm=arm, seed=s, epochs=f"{p['epochs_done']}/{p['max_epoch']}", finished=bool(p.get("finished")), test_done=bool(f),
                raw_epoch=(f["raw"]["epoch_1based"] if f else b.get("epoch", -1) + 1), raw_val=(f["raw"]["val_metric"] if f else b.get("val_metric", NAN)), raw_test=(f["raw"]["test_metric"] if f else NAN),
                ema_epoch=(f["ema"]["epoch_1based"] if f and "ema" in f else be.get("epoch", -1) + 1), ema_val=(f["ema"]["val_metric"] if f and "ema" in f else be.get("val_metric", NAN)),
                ema_test=(f["ema"]["test_metric"] if f and "ema" in f else NAN),
                hours=sum(_nanify(h["seconds"])) / 3600, train_s_per_epoch=float(np.mean(ep_tr)) if ep_tr else NAN, eval_s_per_epoch=float(np.mean(ep_ev)) if ep_ev else NAN,
                total_s_per_epoch=float(np.mean(_nanify(h["seconds"]))) if h["seconds"] else NAN, nonfinite_skipped=int(np.nansum(_nanify(h.get("nonfinite_skipped")))),
                oom_skipped=int(np.nansum(_nanify(h.get("oom_skipped")))), gpu=(p.get("env") or {}).get("gpu"), params=p.get("params"), n_resumes=len(p.get("resumes", [])))

def per_seed_table(arm=None, epochs=None, seeds=None):
    arm = ARM if arm is None else arm
    rows = [r for r in (_seed_row(arm, s, epochs) for s in (SEEDS if seeds is None else seeds)) if r]
    return pd.DataFrame(rows)

def show_per_seed(arm=None, seeds=None):
    arm = ARM if arm is None else arm
    df = per_seed_table(arm, seeds=seeds)
    if not len(df):
        print(f"no seeds found for arm {arm} yet"); return df
    show = df[["seed", "epochs", "raw_epoch", "raw_val", "raw_test", "ema_epoch", "ema_val", "ema_test", "hours", "train_s_per_epoch", "total_s_per_epoch"]]
    print(f"{REPORT_NAME[arm]} | {tag_for(arm)} | {METRIC_LABEL} ({DIRECTION})\n" + show.round(4).to_string(index=False))
    d = df[df.test_done]
    if len(d):
        print(f"\nmean ± sample SD (ddof=1) over {len(d)} seed(s): raw test {d.raw_test.mean():.4f} ± {sample_sd(d.raw_test):.4f} | EMA test {d.ema_test.mean():.4f} ± {sample_sd(d.ema_test):.4f}")
        print("A mean ± SD over fewer than 3 seeds is only a description; do not call it a confidence interval.")
    return df

def plot_val_curves(arms=MAIN_ARMS, epochs=None, seeds=None, out_dir=None):
    """Validation score vs epoch for raw and EMA weights, one panel per seed, selected checkpoints marked (best in the metric's direction). Validation only."""
    seeds = SEEDS if seeds is None else seeds
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.2 * len(seeds), 4.2), squeeze=False)
    colors = {"GPS_ema": "#52514e", "PairHGT": "#2a78d6"}
    for ax, s in zip(axes[0], seeds):
        for arm in arms:
            p = read_progress(arm, s, epochs)
            if p is None:
                continue
            h = p["history"]; c = colors.get(arm, "#888")
            v, e = _nanify(h["val_metric"]), _nanify(h["ema_val_metric"])
            ax.plot(range(1, len(v) + 1), v, color=c, lw=1.2, alpha=0.7, label=f"{REPORT_NAME[arm]} raw")
            ax.plot(range(1, len(e) + 1), e, color=c, lw=2.0, ls="--", label=f"{REPORT_NAME[arm]} EMA")
            b = best_index(v)
            if b >= 0:
                ax.plot(b + 1, v[b], "o", ms=7, color=c, mec="white", mew=1.2)
            b = best_index(e)
            if b >= 0:
                ax.plot(b + 1, e[b], "s", ms=7, color=c, mec="white", mew=1.2)
        ax.set(title=f"seed {s} (circle = selected raw, square = selected EMA)", xlabel="epoch", ylabel=f"validation {METRIC_LABEL} ({DIRECTION})")
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.tight_layout()
    path = Path(out_dir or CONF_OUT_DIR) / f"validation_curves_{'_'.join(arms)}_ep{GPS_EPOCHS if epochs is None else epochs}.png"
    fig.savefig(path, dpi=160)
    plt.show(); plt.close(fig)
    return path

def run_manifest(seeds_glob=True, out_dir=None):
    """One row per (arm, seed) found under checkpoints/gps_conf_*_<dataset>: everything needed to trace a number in the report."""
    rows = []
    for arm in MAIN_ARMS:
        root = CHECKPOINT_ROOT / tag_for(arm)
        for sd in (sorted(root.glob("seed*")) if root.exists() else []):
            try:
                s = int(sd.name[4:])
            except ValueError:
                continue
            p = read_progress(arm, s)
            if p is None:
                continue
            f = p.get("final"); r = _seed_row(arm, s)
            rows.append(dict(report_model=REPORT_NAME[arm], notebook_arm=arm, dataset=DATASET, metric=METRIC, higher_is_better=HIGHER_IS_BETTER, protocol=p.get("protocol"),
                             notebook_version=p.get("notebook_version"), epochs=GPS_EPOCHS, seed=s, finished=r["finished"], progress_json=str(sd / "progress.json"),
                             best_ckpt=str(sd / "best.pt"), best_ckpt_sha=(f or {}).get("raw", {}).get("checkpoint_sha256_16"), best_ema_ckpt=str(sd / "best_ema.pt"),
                             best_ema_ckpt_sha=(f or {}).get("ema", {}).get("checkpoint_sha256_16"), raw_best_val_epoch=r["raw_epoch"], raw_val=r["raw_val"], raw_test=r["raw_test"],
                             ema_best_val_epoch=r["ema_epoch"], ema_val=r["ema_val"], ema_test=r["ema_test"], params=r["params"], gpu=r["gpu"], hours=r["hours"],
                             train_s_per_epoch=r["train_s_per_epoch"], eval_s_per_epoch=r["eval_s_per_epoch"], total_s_per_epoch=r["total_s_per_epoch"], nonfinite_skipped=r["nonfinite_skipped"],
                             oom_skipped=r["oom_skipped"], config_hash=p.get("config_hash"), n_resumes=r["n_resumes"], resume_gpus="/".join(sorted({e["gpu"] for e in p.get("resumes", [])})),
                             pair_cell_budget=(p.get("exec_settings") or {}).get("pair_cell_budget"), pair_checkpoint=(p.get("exec_settings") or {}).get("pair_checkpoint"),
                             test_first_evaluated=(f or {}).get("test_evaluated_at"), test_passes=(f or {}).get("test_passes")))
    m = pd.DataFrame(rows)
    od = Path(out_dir or CONF_OUT_DIR)
    if len(m):
        m.to_csv(od / "run_manifest.csv", index=False)
        atomic_json_dump(_clean(dict(schema="pairhgt_generalization_run_manifest_v1", dataset=DATASET, written=time.strftime("%Y-%m-%d %H:%M:%S"), rows=rows)), od / "run_manifest.json")
        print(f"run manifest: {len(m)} row(s) -> {od / 'run_manifest.csv'}")
    return m

def cost_table(arms=MAIN_ARMS, seeds=None, out_dir=None):
    """Seconds per epoch split into training (includes the EMA update) and validation (raw + EMA weights). Compare arms only if they ran on the SAME GPU, each with the GPU alone."""
    rows = []
    for arm in arms:
        d = pd.DataFrame([r for r in (_seed_row(arm, s) for s in (SEEDS if seeds is None else seeds)) if r])
        if len(d):
            rows.append(dict(model=REPORT_NAME[arm], gpu="/".join(sorted(set(map(str, d.gpu)))), seeds=len(d), params=int(d.params.iloc[0]), train_s_per_epoch=d.train_s_per_epoch.mean(),
                             val_eval_s_per_epoch=d.eval_s_per_epoch.mean(), total_s_per_epoch=d.total_s_per_epoch.mean(), hours_per_seed=d.hours.mean()))
    t = pd.DataFrame(rows)
    if len(t):
        if "GPS + EMA" in set(t.model):
            b = t[t.model == "GPS + EMA"].iloc[0]
            t["time_vs_GPS+EMA"] = [r.total_s_per_epoch / b.total_s_per_epoch if r.gpu == b.gpu else NAN for r in t.itertuples()]
        t.to_csv(Path(out_dir or CONF_OUT_DIR) / f"cost_table_{'_'.join(arms)}_ep{GPS_EPOCHS}.csv", index=False)
        print(t.round(2).to_string(index=False))
        print("train = training steps incl. EMA update; val_eval = validation of raw + EMA weights; no test pass inside an epoch (protocol v2). "
              "For the thesis cost table use only seeds that had the GPU alone.")
    return t

PER_SEED = show_per_seed(ARM)
if any(read_progress(a, s) for a in MAIN_ARMS for s in SEEDS):
    plot_val_curves(MAIN_ARMS, seeds=SEEDS)
MANIFEST = run_manifest()
COST = cost_table()
