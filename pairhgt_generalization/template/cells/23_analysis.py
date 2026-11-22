# --- Evaluation and error analysis on the selected checkpoints (optional, EXPLORATORY; runs after final_test; safe to rerun) ---
# Everything below is computed from the outputs saved by final_test (best_preds.npz = raw weights, best_ema_preds.npz = EMA weights), so it needs no retraining and
# never evaluates the test split again. Classification (molhiv, Peptides-func): the molpcba analysis. Regression (Peptides-struct): predicted vs true, residuals, MAE per target.
import warnings
from sklearn.metrics import roc_curve, precision_recall_curve, cohen_kappa_score

ECE_BINS, TOPK_MAX, THR_DEFAULT = 15, 5, 0.5
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#2f9e6b", "#8a8a85", "#0b0b0b"

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z.astype(np.float64), -60, 60)))

def load_final_preds(seed, kind="raw", ckpt_dir=None):
    """Outputs and targets of the selected checkpoint, as written by final_test (test outputs exist only after final_test)."""
    sd = Path(ckpt_dir or seed_dir(seed))
    prog = load_progress(seed, sd)
    fin = (prog or {}).get("final") or {}
    if kind not in fin:
        raise FileNotFoundError(f"{sd}: final_test has not run for the {kind} weights")
    d = np.load(sd / ("best_preds.npz" if kind == "raw" else "best_ema_preds.npz"))
    assert int(d["epoch"]) == fin[kind]["epoch"], f"saved outputs are from epoch {int(d['epoch'])+1}, the selected epoch is {fin[kind]['epoch']+1}"
    return {k: d[k] for k in ("val_pred", "val_y", "test_pred", "test_y")}, prog

def binary_ece(p, y, bins=ECE_BINS):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece, rows, n = 0.0, [], len(p)
    for b in range(bins):
        m = idx == b
        if m.any():
            mp, fp_ = float(p[m].mean()), float(y[m].mean())
            ece += m.sum() / n * abs(mp - fp_)
            rows.append(dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()), mean_pred=mp, frac_pos=fp_))
    return float(ece), rows

def _safe_kappa(y, pred):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            k = cohen_kappa_score(y, pred)
            return float(k) if np.isfinite(k) else float("nan")
        except Exception:
            return float("nan")

def prf(tp, fp, fn):
    pr = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) and np.isfinite(rc) else 0.0
    return pr, rc, f1

def best_f1_threshold(logits, y):
    """Global probability threshold that maximises pooled F1 on VALIDATION; applied unchanged to test."""
    pr, rc, th = precision_recall_curve(y, logits)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    k = int(np.argmax(f1))
    return float(_sigmoid(np.array([th[k]]))[0]), float(f1[k])

def task_table(logits, ylab, thr):
    rows = []
    for t in range(logits.shape[1]):
        ok = ~np.isnan(ylab[:, t])
        yt, lt = ylab[ok, t].astype(int), logits[ok, t]
        pt = _sigmoid(lt)
        n, npos = int(ok.sum()), int(yt.sum())
        pred = (pt >= thr).astype(int)
        tp, fp = int(((pred == 1) & (yt == 1)).sum()), int(((pred == 1) & (yt == 0)).sum())
        fn, tn = int(((pred == 0) & (yt == 1)).sum()), int(((pred == 0) & (yt == 0)).sum())
        pr, rc, f1 = prf(tp, fp, fn)
        two = 0 < npos < n
        rows.append(dict(task=t, n_labelled=n, n_pos=npos, prevalence=npos / n if n else float("nan"), tp=tp, fp=fp, fn=fn, tn=tn, precision=pr, recall=rc, f1=f1,
                         error_rate=(fp + fn) / n if n else float("nan"), ap=eval_ap(ylab[:, t:t + 1], logits[:, t:t + 1]) if two else float("nan"),
                         roc_auc=float(roc_auc_score(yt, lt)) if two else float("nan"), kappa=_safe_kappa(yt, pred) if two else float("nan"),
                         ece=binary_ece(pt, yt, 10)[0] if two else float("nan"), brier=float(np.mean((pt - yt) ** 2)) if n else float("nan")))
    return pd.DataFrame(rows)

def interp_roc(yt, lt, grid):
    fpr, tpr, _ = roc_curve(yt, lt)
    return np.interp(grid, fpr, tpr)

def interp_pr(yt, lt, grid):
    pr, rc, _ = precision_recall_curve(yt, lt)
    return np.array([pr[rc >= r].max() if (rc >= r).any() else 0.0 for r in grid])

def measure_inference(seed, ckpt_dir=None, n_latency=200, warm=10):
    """Forward-pass cost of the selected raw model on the test set: batched forward time and single-graph latency (hardware dependent; stored with the environment)."""
    ck = safe_torch_load(Path(ckpt_dir or seed_dir(seed)) / "best.pt", map_location=DEVICE)
    model = build_model(CFG).to(DEVICE); model.load_state_dict(ck["model"]); model.eval()
    sync = (lambda: torch.cuda.synchronize()) if DEVICE.type == "cuda" else (lambda: None)
    with torch.no_grad():
        batches = [b.to(DEVICE) for b in PyGDataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=0)]
        for b in batches[:3]:
            model(b)
        sync(); t0 = time.perf_counter()
        for b in batches:
            model(b)
        sync(); fwd = time.perf_counter() - t0
        del batches
        lat = []
        for i, b in enumerate(PyGDataLoader(test_ds[:n_latency + warm], batch_size=1, shuffle=False, num_workers=0)):
            b = b.to(DEVICE); sync(); t = time.perf_counter(); model(b); sync()
            if i >= warm:
                lat.append(1000 * (time.perf_counter() - t))
    n = len(test_ds)
    return dict(device=ENV_INFO["gpu"], n_graphs=int(n), batch_size=CFG["batch_size"], forward_total_s=fwd, forward_ms_per_graph=1000 * fwd / n,
                latency_bs1_ms_median=float(np.median(lat)), latency_bs1_ms_p95=float(np.percentile(lat, 95)), env=ENV_INFO)

def _fig(name, fig, out_dir, tag):
    fig.tight_layout(); fig.savefig(Path(out_dir) / f"{tag}_{name}.png", dpi=140); plt.show(); plt.close(fig)

def analyse_classification(d, prog, tag, out_dir, kind):
    vl, vy, tl, ty = d["val_pred"], d["val_y"], d["test_pred"], d["test_y"]
    vok, tok = ~np.isnan(vy), ~np.isnan(ty)
    vpool_l, vpool_y = vl[vok], vy[vok].astype(int)
    rows, cols = np.nonzero(tok)
    tpool_l, tpool_y = tl[rows, cols], ty[rows, cols].astype(int)
    tpool_p = _sigmoid(tpool_l)
    thr_f1, val_f1 = best_f1_threshold(vpool_l, vpool_y)
    df = task_table(tl, ty, thr_f1)
    official = eval_metric(ty, tl)
    recorded = prog["final"][kind]["test_metric"]
    print(f"  {kind}: test {METRIC_LABEL} {official:.4f} (progress.json {recorded:.4f}{'; WARNING: differs' if abs(official - recorded) > 1e-6 else ''}) | "
          f"macro AP {df.ap.mean():.4f} | macro ROC-AUC {df.roc_auc.mean():.4f} | macro F1 {df.f1.mean():.4f} (threshold {thr_f1:.3f}, validation-F1 optimal)")
    ece, ece_rows = binary_ece(tpool_p, tpool_y)
    micro = dict(ap=float(average_precision_score(tpool_y, tpool_l)), roc_auc=float(roc_auc_score(tpool_y, tpool_l)), brier=float(np.mean((tpool_p - tpool_y) ** 2)), ece=ece,
                 n_labelled=int(len(tpool_y)), n_pos=int(tpool_y.sum()), threshold=thr_f1, val_f1_at_threshold=val_f1)
    grid = np.unique(np.concatenate([np.linspace(0, 1, 201), np.logspace(-5, 0, 60)])); rgrid = np.linspace(0, 1, 201)
    roc_m, pr_m = interp_roc(tpool_y, tpool_l, grid), interp_pr(tpool_y, tpool_l, rgrid)
    test_ids = np.asarray(split_idx["test"]); smiles = load_smiles()
    neg_i, pos_i = np.where(tpool_y == 0)[0], np.where(tpool_y == 1)[0]
    conf = lambda sel: [dict(graph_index=int(test_ids[rows[i]]), task=int(cols[i]), prob=float(tpool_p[i]), smiles=(smiles[int(test_ids[rows[i]])] if smiles is not None else None)) for i in sel]
    out = dict(metric_official=official, per_task=df.to_dict("records"), micro=micro, calibration_bins=ece_rows,
               most_confident_false_positives=conf(neg_i[np.argsort(-tpool_l[neg_i])[:5]]), most_confident_false_negatives=conf(pos_i[np.argsort(tpool_l[pos_i])[:5]]),
               curves=dict(roc_fpr=grid, roc_tpr_micro=roc_m, pr_recall=rgrid, pr_precision_micro=pr_m))
    df.to_csv(Path(out_dir) / f"{tag}_per_task_metrics.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].plot(grid, roc_m, color=BLUE, lw=2, label=f"pooled over tasks, AUC {micro['roc_auc']:.3f}"); ax[0].plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":")
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC ({kind} weights)"); ax[0].legend(fontsize=8)
    ax[1].plot(rgrid, pr_m, color=BLUE, lw=2, label=f"pooled, AP {micro['ap']:.3f}"); ax[1].axhline(tpool_y.mean(), color=INK, lw=0.8, ls=":", label=f"positive rate {tpool_y.mean():.3f}")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (interpolated)"); ax[1].legend(fontsize=8)
    mp = [r["mean_pred"] for r in ece_rows]; fp_ = [r["frac_pos"] for r in ece_rows]
    ax[2].plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":"); ax[2].plot(mp, fp_, color=BLUE, marker="o", lw=1.4, label=f"ECE {ece:.4f}, Brier {micro['brier']:.4f}")
    ax[2].set(xlabel="mean predicted probability", ylabel="observed positive rate", title=f"Reliability ({ECE_BINS} equal-width bins)"); ax[2].legend(fontsize=8)
    _fig(f"{kind}_roc_pr_calibration", fig, out_dir, tag)
    return out

def analyse_regression(d, prog, tag, out_dir, kind):
    vp, vy, tp, ty = d["val_pred"], d["val_y"], d["test_pred"], d["test_y"]
    official = eval_metric(ty, tp)
    recorded = prog["final"][kind]["test_metric"]
    res = tp - ty
    per = pd.DataFrame(dict(target=TARGET_NAMES[: ty.shape[1]], mae=np.abs(res).mean(0), bias=res.mean(0), sd_residual=res.std(0, ddof=1),
                            pearson_r=[float(np.corrcoef(tp[:, j], ty[:, j])[0, 1]) for j in range(ty.shape[1])]))
    print(f"  {kind}: test MAE {official:.4f} (progress.json {recorded:.4f}{'; WARNING: differs' if abs(official - recorded) > 1e-6 else ''}) | "
          f"per-target MAE {per.mae.min():.4f} to {per.mae.max():.4f}")
    per.to_csv(Path(out_dir) / f"{tag}_{kind}_per_target_mae.csv", index=False)
    T_ = ty.shape[1]; nc = 4; nr = math.ceil(T_ / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.6 * nr), squeeze=False)
    for j in range(nr * nc):
        a = axes[j // nc][j % nc]
        if j >= T_:
            a.axis("off"); continue
        a.scatter(ty[:, j], tp[:, j], s=3, alpha=0.35, color=BLUE)
        lo, hi = float(min(ty[:, j].min(), tp[:, j].min())), float(max(ty[:, j].max(), tp[:, j].max()))
        a.plot([lo, hi], [lo, hi], color=INK, lw=0.8, ls=":")
        a.set(title=f"{per.target[j]} (MAE {per.mae[j]:.3f})", xlabel="true (standardised)", ylabel="predicted")
    _fig(f"{kind}_pred_vs_true", fig, out_dir, tag)
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), squeeze=False)
    for j in range(nr * nc):
        a = axes[j // nc][j % nc]
        if j >= T_:
            a.axis("off"); continue
        a.hist(res[:, j], bins=60, color=BLUE, alpha=0.85); a.axvline(0, color=INK, lw=0.8)
        a.set(title=f"{per.target[j]}: residual (bias {per.bias[j]:+.3f})", xlabel="predicted - true", ylabel="test graphs")
    _fig(f"{kind}_residuals", fig, out_dir, tag)
    return dict(metric_official=official, per_target=per.to_dict("records"))

def analyse_seed(seed, ckpt_dir=None, out_dir=None, kinds=("raw", "ema"), inference=True):
    sd = Path(ckpt_dir or seed_dir(seed))
    prog = load_progress(seed, sd)
    if prog is None or not prog.get("final"):
        print(f"seed {seed}: final_test has not run yet (no test outputs); skipped"); return None
    if ANALYSIS_ONLY_IF_FINISHED and not prog["finished"]:
        print(f"seed {seed}: not finished; skipped (ANALYSIS_ONLY_IF_FINISHED)"); return None
    od = Path(out_dir or OUTPUT_DIR); tag = f"{RUN_TAG}_seed{seed}"
    full = dict(schema="pairhgt_generalization_analysis_v1", dataset=DATASET, run_tag=RUN_TAG, seed=seed, metric=METRIC, exploratory=True)
    for kind in kinds:
        d, _ = load_final_preds(seed, kind, sd)
        full[kind] = (analyse_regression if TASK_TYPE == "regression" else analyse_classification)(d, prog, tag, od, kind)
    if inference:
        full["inference"] = measure_inference(seed, sd)
    atomic_json_dump(_clean(full), od / f"{tag}_analysis.json")
    print(f"  saved: {tag}_analysis.json and figures in {od}")
    return full

ANALYSIS = {}
if RUN_ANALYSIS and DEBUG_OK:
    for _s in SEEDS:
        ANALYSIS[_s] = analyse_seed(_s)
