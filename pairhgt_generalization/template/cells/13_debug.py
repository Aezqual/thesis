# --- Debug cell: the verification checks (CPU checks first, then GPU), the molpcba unit tests (A1, A2), memory and cost probe, prereg files ---
# Every check prints PASS or FAIL with the time it took; any FAIL stops the notebook. The two-runs-at-once probe of molhiv needs two processes and is run by
# tests/verify_generalization.py (it calls run_debug() of this cell and adds that probe).
import networkx as nx
from torch_geometric.data import Data, Batch

DEBUG_OK = False

def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

def _short(detail):
    s = detail.get("summary") if isinstance(detail, dict) else None
    return f"| {s}" if s else ""

class CheckLog:
    """Runs one check, prints PASS / FAIL with its time, keeps the record; raises on FAIL (stop_on_fail)."""
    def __init__(self, stop_on_fail=True):
        self.rows, self.stop_on_fail = [], stop_on_fail
    def run(self, cid, name, fn, device="cpu"):
        t0 = time.time()
        err = None
        try:
            passed, detail = fn()
        except Exception as e:                                   # an exception inside a check is a FAIL, never a silent skip
            import traceback
            passed, detail, err = False, {}, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}"
        dt = time.time() - t0
        self.rows.append(dict(id=str(cid), name=name, device=device, passed=bool(passed), seconds=round(dt, 2), detail=_clean(detail), error=err))
        print(f"[{'PASS' if passed else 'FAIL'}] check {cid}: {name} ({dt:.1f} s, {device}) {_short(detail)}" + (f"\n    ERROR {err}" if err else ""))
        if not passed and self.stop_on_fail:
            raise AssertionError(f"debug check {cid} failed: {name}" + (f" ({err.splitlines()[0]})" if err else f" {detail}"))
        return detail

def _all(sub):
    return all(bool(v) for v in sub.values())

def _graph_sizes():
    nptr = dataset.slices["x"]
    return (nptr[1:] - nptr[:-1]).numpy()

def _rand_subset(n_total, k, seed):
    return np.random.RandomState(seed).choice(n_total, min(k, n_total), replace=False).astype(np.int64)

def _eval_subset(ds, k, seed):
    """k graphs of a split; for one binary task at least 16 positives are included, so ROC-AUC is defined on the subset."""
    idx = _rand_subset(len(ds), k, seed)
    if TASK_TYPE == "binary":
        y = dataset._data.y[torch.as_tensor(list(ds.indices()), dtype=torch.long)][:, 0].numpy()
        pos = np.random.RandomState(seed).permutation(np.where(y == 1)[0])[:16]
        idx = np.concatenate([pos, np.setdiff1d(idx, pos)])[:k]
    return idx.astype(np.int64)

class CountingLoader:                                  # counts how often the test loader is iterated
    def __init__(self, inner): self.inner, self.n = inner, 0
    def __iter__(self): self.n += 1; return iter(self.inner)
    def __len__(self): return len(self.inner)
    def __getattr__(self, k): return getattr(self.inner, k)

NODE_KEYS = ("x", "pestat_RWSE", "EigVecs", "EigVals", "lid", "batch")
def permute_nodes(b, perm):
    """The same batch with its nodes in another order (all node-level tensors permuted, edges relabelled)."""
    invp = torch.empty_like(perm); invp[perm] = torch.arange(perm.numel(), device=perm.device)
    b2 = b.clone()
    for k in NODE_KEYS:
        if k in b.keys():
            setattr(b2, k, getattr(b, k)[perm])
    b2.edge_index = invp[b.edge_index]
    return b2

def _to64(b):
    for k in ("pestat_RWSE", "EigVecs", "EigVals"):
        if k in b.keys():
            setattr(b, k, getattr(b, k).double())
    return b

# ---------- shortest-path buckets: the specification of the prompt, written out independently of SPD_BUCKET_EDGES ----------
PROMPT_BUCKET_RANGES = ([(k, k) for k in range(0, 9)] + [(9, 12), (13, 16), (17, 24), (25, 32), (33, 48), (49, 64)]) if SPD_MODE == "cached" else [(k, k) for k in range(0, SPD_MAX + 1)]
def spec_bucket(d):
    """Bucket of a shortest-path length d (inf = disconnected) according to the prompt: the listed ranges, then one bucket for 'farther or disconnected'."""
    if d is not None and math.isfinite(d):
        for b, (lo, hi) in enumerate(PROMPT_BUCKET_RANGES):
            if lo <= d <= hi:
                return b
    return len(PROMPT_BUCKET_RANGES)

def _graph_data(n, edges):
    ei = torch.tensor(edges, dtype=torch.long).t() if len(edges) else torch.zeros(2, 0, dtype=torch.long)
    if ei.numel():
        ei = torch.cat([ei, ei.flip(0)], dim=1)
    return Data(x=torch.zeros(n, 9, dtype=torch.int16), edge_index=ei, edge_attr=torch.zeros(ei.size(1), 3, dtype=torch.int8), y=torch.zeros(1, GPS_CFG["num_tasks"]))

def _attach_spd(d):
    n = d.num_nodes
    d.spd = torch.from_numpy(spd_bucket_ids(d.edge_index.numpy(), n, SPD_BUCKET_EDGES).ravel())
    d.lid = torch.arange(n, dtype=torch.int16)
    return d

def model_buckets(datas, budget=2_000):
    """Bucket matrices produced by the MODEL's code path (PairPlan chunks + shortest_path_buckets or cached_buckets), one (n, n) array per graph."""
    b = Batch.from_data_list(datas)
    plan = PairPlan(b.batch, b.edge_index, budget)
    out = [None] * len(datas)
    far = N_SPD_BUCKETS - 1
    for ch in plan.chunks:
        m = cached_buckets(ch, plan, b, far) if SPD_MODE == "cached" else shortest_path_buckets(ch, SPD_MAX)
        for r in range(ch.B):
            g = int(ch.g[r]); n = int(plan.counts[g])
            out[g] = m[r, :n, :n].numpy()
    return out

def nx_buckets(n, edge_index):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edge_index.t().tolist())
    dist = dict(nx.all_pairs_shortest_path_length(G))
    return np.array([[spec_bucket(dist[i].get(j, math.inf)) for j in range(n)] for i in range(n)])

def _graphgps_eval_ap(y_true, y_pred):
    """Verbatim copy of graphgps/metrics_ogb.py eval_ap (the GraphGPS metric function), for check 3."""
    ap_list = []
    for i in range(y_true.shape[1]):
        if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == 0) > 0:
            is_labeled = y_true[:, i] == y_true[:, i]
            ap = average_precision_score(y_true[is_labeled, i], y_pred[is_labeled, i])
            ap_list.append(ap)
    if len(ap_list) == 0:
        raise RuntimeError('No positively labeled data available. Cannot compute Average Precision.')
    return {'ap': sum(ap_list) / len(ap_list)}


def run_debug(write_prereg_files=True, adopt_memory_choice=False, stop_on_fail=True, only=None):
    """All checks. only: optional set of check ids to run (the others are skipped and listed as skipped). Returns the report dict."""
    t_all = time.time()
    log = CheckLog(stop_on_fail)
    want = (lambda cid: only is None or str(cid) in {str(x) for x in only})
    report = dict(dataset=DATASET, arm_of_notebook=ARM, written=None, checks=log.rows, choices={}, env=ENV_INFO)
    T = GPS_CFG["num_tasks"]
    sizes = _graph_sizes()

    # ======================= CPU checks =======================
    print(f"== CPU checks ({DATASET}) ==")
    def cA1():
        sub = {}
        tdir = DEBUG_DIR / "_io_test"; tdir.mkdir(parents=True, exist_ok=True)
        f = tdir / "x.pt"
        safe_torch_save(dict(v=1), f); safe_torch_save(dict(v=2), f)
        sub["safe_torch_save keeps a .prev copy"] = f.with_suffix(".prev").exists() and safe_torch_load(f)["v"] == 2
        with open(f, "wb") as fh:
            fh.write(b"corrupt")
        sub["corrupt checkpoint falls back to .prev"] = safe_torch_load(f)["v"] == 1
        shutil.rmtree(tdir, ignore_errors=True)
        W, Tt = GPS_CFG["warmup_epochs"], GPS_CFG["max_epoch"]
        sub["lr schedule: 1e-6 at epoch 0, peak after warm-up, near 0 at the end"] = abs(lr_factor(0, W, Tt) - 1e-6) < 1e-12 and abs(lr_factor(W, W, Tt) - 1.0) < 1e-9 and lr_factor(Tt - 1, W, Tt) < 1e-3
        set_seed(3)
        tiny = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
        e0 = EMA(tiny, 0.9)
        with torch.no_grad():
            for p_ in tiny.parameters():
                p_.add_(1.0)
            tiny[1].running_mean.add_(2.0)
        before = {k: v.clone() for k, v in e0.shadow.items()}
        for _ in range(5):
            e0.update()
        live0 = {k: v.clone() for k, v in tiny.state_dict().items()}
        moved = all(float((e0.shadow[k] - before[k]).abs().sum()) > 0 for k in before if before[k].dtype.is_floating_point and float((live0[k] - before[k]).abs().sum()) > 0)
        for _ in range(3000):
            e0.update()
        conv = all(float((e0.shadow[k] - tiny.state_dict()[k]).abs().max()) < 1e-3 for k in before if before[k].dtype.is_floating_point)
        sub["EMA moves toward the live weights and BatchNorm statistics, and converges to them"] = moved and conv
        em_ = e0.averaged(tiny)
        sub["EMA eval model carries the averaged state (separate copy)"] = em_ is not tiny and torch.allclose(em_[0].weight, tiny[0].weight, atol=1e-3)
        e1 = EMA(tiny, 0.9); e1.update(); e2 = EMA(tiny, 0.9); e2.load(e1.state())
        sub["EMA state saves and loads exactly"] = e2.n == e1.n and all(torch.equal(e1.shadow[k], e2.shadow[k]) for k in e1.shadow)
        sub["sample SD uses ddof = 1"] = abs(sample_sd([1.0, 2.0, 3.0]) - 1.0) < 1e-12
        return _all(sub), dict(sub=sub, summary=f"{sum(sub.values())}/{len(sub)} self-tests")
    if want("A1"): log.run("A1", "self-tests kept from the molpcba debug cell (IO, LR schedule, EMA)", cA1)

    def c1():
        nptr = dataset.slices["x"]
        tr, va, te = (set(split_idx[k].tolist()) for k in ("train", "valid", "test"))
        Y = dataset._data.y.numpy()
        x, ea = dataset._data.x, dataset._data.edge_attr
        adims, bdims = get_atom_feature_dims(), get_bond_feature_dims()
        ecount = (dataset.slices["edge_index"][1:] - dataset.slices["edge_index"][:-1]).numpy()
        sub = {"split sizes are the official ones": (len(train_ds), len(val_ds), len(test_ds)) == tuple(EXPECTED_SPLIT),
               "number of tasks": Y.shape[1] == T,
               "no graph index in two splits": not (tr & va) and not (tr & te) and not (va & te),
               "the three splits cover the dataset": len(tr | va | te) == len(dataset),
               "atom features fit the OGB atom encoder": x.shape[1] == len(adims) and int(x.min()) >= 0 and all(int(x[:, j].max()) < adims[j] for j in range(len(adims))),
               "bond features fit the OGB bond encoder": ea.shape[1] == len(bdims) and int(ea.min()) >= 0 and all(int(ea[:, j].max()) < bdims[j] for j in range(len(bdims)))}
        stats = dict(nodes=dict(mean=float(sizes.mean()), median=float(np.median(sizes)), min=int(sizes.min()), max=int(sizes.max()), sd=float(sizes.std(ddof=1))),
                     edges_directed=dict(mean=float(ecount.mean()), max=int(ecount.max())), atom_feature_dims=adims, bond_feature_dims=bdims,
                     label_nan_rate={k: float(np.isnan(Y[split_idx[s].numpy()]).mean()) for k, s in (("train", "train"), ("valid", "valid"), ("test", "test"))})
        if NODE_STATS:
            sub[f"node count: mean about {NODE_STATS['mean']}, max {NODE_STATS['max']}"] = abs(stats["nodes"]["mean"] - NODE_STATS["mean"]) <= NODE_STATS["tol"] and stats["nodes"]["max"] == NODE_STATS["max"]
        if TASK_TYPE != "regression":
            pr = {s: np.nanmean(Y[split_idx[s].numpy()].astype(np.float64), axis=0).round(4).tolist() for s in ("train", "valid", "test")}
            stats["positive_rate_per_task"] = pr
            stats["positives_per_task_train"] = np.nansum(Y[split_idx["train"].numpy()], axis=0).astype(int).tolist()
            sub["every task has both classes in every split"] = all(0 < v < 1 for s in pr for v in pr[s])
            summ = f"positive rate per task (train) {pr['train']}"
        else:
            yt = Y[split_idx["train"].numpy()]
            m, sd = yt.mean(0), yt.std(0, ddof=1)
            stats["train_target_mean"], stats["train_target_sd"] = m.astype(np.float64).round(4).tolist(), sd.astype(np.float64).round(4).tolist()
            stats["targets_standardised_on_train"] = bool(np.all(np.abs(m) < 0.05) and np.all(np.abs(sd - 1) < 0.05))
            yall = Y
            stats["all_target_mean"], stats["all_target_sd"] = yall.mean(0).astype(np.float64).round(4).tolist(), yall.std(0, ddof=1).astype(np.float64).round(4).tolist()
            summ = f"targets on train: |mean| <= {np.abs(m).max():.3f}, SD {sd.min():.3f} to {sd.max():.3f} (standardised: {stats['targets_standardised_on_train']}; used as provided, not standardised again)"
        return _all(sub), dict(sub=sub, stats=stats, summary=f"splits {len(train_ds)}/{len(val_ds)}/{len(test_ds)}, {T} tasks, nodes mean {stats['nodes']['mean']:.1f} max {stats['nodes']['max']}, "
                                                          f"NaN rate {stats['label_nan_rate']['train']:.3f}; {summ}")
    if want(1): log.run(1, "data: split sizes, tasks, disjoint splits, node counts, labels / targets, feature dimensions", c1)

    def c2():
        sub = {}
        yb = torch.tensor([[1., 0., float("nan")], [0., float("nan"), 1.]])
        lg = torch.tensor([[0.3, -1.2, 5.0], [0.7, 2.0, -0.4]], requires_grad=True)
        L1_ = masked_bce(lg, yb)
        obs = yb == yb
        L1v = float(L1_.detach())
        official = F.binary_cross_entropy_with_logits(lg[obs], yb[obs])
        manual = torch.stack([-(1 if yb[i, j] == 1 else 0) * F.logsigmoid(lg[i, j]) - (1 if yb[i, j] == 0 else 0) * F.logsigmoid(-lg[i, j]) for i, j in obs.nonzero().tolist()]).mean()
        L1_.backward()
        naive = (-(yb * F.logsigmoid(lg.detach()) + (1 - yb) * F.logsigmoid(-lg.detach())) * obs.float()).sum() / obs.sum()
        sub["BCE, one missing target per row: finite and equal to the mean over the 4 observed entries (hand-computed and official expression)"] = \
            bool(torch.isfinite(L1_)) and abs(L1v - float(official.detach())) < 1e-7 and abs(L1v - float(manual.detach())) < 1e-6
        sub["BCE gradient is finite and exactly zero on the missing entries"] = bool(torch.isfinite(lg.grad).all()) and float(lg.grad[~obs].abs().sum()) == 0.0
        sub["(why indexing is needed) a 0/1 mask on a per-entry loss gives NaN"] = not bool(torch.isfinite(naive))
        sub["a batch without observed targets gives a finite zero loss"] = float(masked_bce(torch.zeros(2, 3, requires_grad=True), torch.full((2, 3), float("nan")))) == 0.0
        pr = torch.tensor([[0.5, -1.0, 2.0], [0.0, 0.25, -0.75]]); yr = torch.tensor([[1.0, 0.0, 1.5], [-0.5, 0.25, 0.25]])
        hand = (0.5 + 1.0 + 0.5 + 0.5 + 0.0 + 1.0) / 6
        sub["L1 loss equals the hand-computed mean absolute error (and nn.L1Loss)"] = abs(float(l1_loss(pr, yr)) - hand) < 1e-7 and abs(float(nn.L1Loss()(pr, yr)) - hand) < 1e-7
        return _all(sub), dict(sub=sub, loss_of_this_dataset=("L1 (mean absolute error)" if TASK_TYPE == "regression" else "BCE with logits over observed entries"),
                               summary=f"BCE {L1v:.5f} (hand {float(manual.detach()):.5f}); L1 {float(l1_loss(pr, yr)):.5f} (hand {hand:.5f}); this dataset uses {'L1' if TASK_TYPE == 'regression' else 'BCE'}")
    if want(2): log.run(2, "loss with missing targets (BCE) and L1 loss against hand-computed values", c2)

    def c3():
        rng = np.random.RandomState(7)
        rows = []
        for r in range(3):
            n = 600
            if METRIC == "ap":
                y = (rng.rand(n, T) < rng.uniform(0.02, 0.6, T)).astype(float)
                y[rng.rand(n, T) < 0.1] = np.nan
                p = rng.randn(n, T)
                ours, ref, ref2 = eval_metric(y, p), _graphgps_eval_ap(y, p)["ap"], Evaluator("ogbg-molpcba")._eval_ap(y, p)["ap"]
                names = ("GraphGPS metrics_ogb.eval_ap (verbatim copy)", "OGB Evaluator._eval_ap")
            elif METRIC == "rocauc":
                y = (rng.rand(n, 1) < 0.035 + 0.05 * r).astype(float)
                p = rng.randn(n, 1) + 0.8 * y
                ours, ref, ref2 = eval_metric(y, p), Evaluator(DATASET).eval({"y_true": y, "y_pred": p})["rocauc"], roc_auc_score(y[:, 0], p[:, 0])
                names = (f"OGB Evaluator('{DATASET}')", "sklearn roc_auc_score")
            else:
                y = rng.randn(n, T)
                p = y + 0.3 * rng.randn(n, T)
                ours, ref, ref2 = eval_metric(y, p), mean_absolute_error(y, p), float(np.abs(y - p).mean())
                names = ("sklearn mean_absolute_error (GraphGPS CustomLogger.regression)", "numpy mean |y - p|")
            rows.append(dict(ours=float(ours), official=float(ref), second=float(ref2), max_diff=float(max(abs(ours - ref), abs(ours - ref2)))))
        worst = max(r["max_diff"] for r in rows)
        return worst < 1e-12, dict(rows=rows, references=names, summary=f"{METRIC_LABEL}: max difference {worst:.1e} on 3 random inputs vs {names[0]} and {names[1]}")
    if want(3): log.run(3, "metric equals the official implementation on 3 random inputs", c3)

    def c4():
        curve = [0.40, 0.31, 0.33, 0.31, 0.45, 0.45]
        def loop_pick(c, higher):
            best, b = (-math.inf if higher else math.inf), -1
            for i, v in enumerate(c):
                if is_better(v, best, higher):
                    best, b = v, i
            return b
        nanc = [float("nan"), 0.3, float("nan"), 0.2]
        sub = {"MAE (lower is better) picks the lowest epoch, the first one on ties": best_index(curve, higher=False) == 1 and loop_pick(curve, False) == 1,
               "AP / ROC-AUC (higher is better) picks the highest epoch, the first one on ties": best_index(curve, higher=True) == 4 and loop_pick(curve, True) == 4,
               "NaN epochs are never selected": best_index(nanc, higher=False) == 3 and best_index(nanc, higher=True) == 1,
               f"this dataset ({METRIC_LABEL}) uses the {'highest' if HIGHER_IS_BETTER else 'lowest'} value": best_index(curve) == (4 if HIGHER_IS_BETTER else 1)}
        return _all(sub), dict(sub=sub, summary=f"curve {curve}: lowest at index {best_index(curve, False)}, highest at index {best_index(curve, True)}; this dataset: {DIRECTION}")
    if want(4): log.run(4, "checkpoint selection follows the metric's direction", c4)

    def c5():
        sub, worst = {}, 0
        dd = list(range(0, 301)) + [math.inf]
        mine = [(int(np.searchsorted(np.asarray(SPD_BUCKET_EDGES, float), d, side="right") - 1) if SPD_MODE == "cached" else (d if (math.isfinite(d) and d <= SPD_MAX) else SPD_MAX + 1)) for d in dd]
        sub["bucket edges are as specified (distances 0 to 300 and disconnected)"] = mine == [spec_bucket(d) for d in dd] and N_SPD_BUCKETS == len(PROMPT_BUCKET_RANGES) + 1
        rng = np.random.RandomState(11)
        graphs = []
        for i in range(20):
            if i < 3:                                              # long paths: distances beyond the last edge (peptides) or beyond SPD_MAX (molhiv)
                n = [90, 70, 12][i] if SPD_MODE == "cached" else [12, 10, 9][i]
                edges = [(k, k + 1) for k in range(n - 1)]
            elif i < 8:                                            # random trees
                n = int(rng.randint(2, 60)); edges = [(k, int(rng.randint(0, k))) for k in range(1, n)]
            else:                                                  # random sparse graphs, often disconnected, plus single nodes
                n = int(rng.randint(1, 45)); m = int(rng.randint(0, 2 * n))
                edges = list({tuple(sorted(e)) for e in rng.randint(0, n, size=(m, 2)).tolist() if e[0] != e[1]})
            graphs.append(_graph_data(n, edges))
        datas = [(_attach_spd(d) if SPD_MODE == "cached" else d) for d in graphs]
        got = model_buckets(datas)
        bad = sum(int(not np.array_equal(g_, nx_buckets(d.num_nodes, d.edge_index))) for g_, d in zip(got, datas))
        sub["20 random graphs (paths, trees, disconnected graphs): model buckets equal networkx shortest paths"] = bad == 0
        big = int(np.argmax(sizes))
        real = [big] + _rand_subset(len(dataset), 4, 5).tolist()
        rd = [dataset[int(g)] for g in real]
        got_r = model_buckets(rd, budget=200_000)
        bad_r = sum(int(not np.array_equal(g_, nx_buckets(d.num_nodes, d.edge_index))) for g_, d in zip(got_r, rd))
        sub[f"5 real graphs (incl. the largest, {int(sizes[big])} nodes): model buckets equal networkx shortest paths"] = bad_r == 0
        if SPD_MODE == "cached":
            sub["the cache holds one n x n block per graph"] = int(dataset._data.spd.numel()) == int((sizes.astype(np.int64) ** 2).sum()) and dataset._data.spd.dtype == torch.int8
            far_share = float((dataset._data.spd[: int((sizes[:200].astype(np.int64) ** 2).sum())] == N_SPD_BUCKETS - 1).float().mean())
        else:
            far_share = None
        hist_b = np.bincount(np.concatenate([g_.ravel() for g_ in got_r]), minlength=N_SPD_BUCKETS).tolist()
        return _all(sub), dict(sub=sub, mismatching_random=bad, mismatching_real=bad_r, real_graph_ids=real, bucket_counts_real=hist_b, share_far_first200=far_share,
                               summary=f"{N_SPD_BUCKETS} buckets, ranges {PROMPT_BUCKET_RANGES[-3:]} + far/disconnected; mismatches random {bad}/20, real {bad_r}/5")
    if want(5): log.run(5, "shortest-path buckets equal networkx on 20 random and 5 real graphs; bucket edges as specified", c5)

    def c6():
        sub = {}
        if GPS_CFG["node_pe"] == "lappe":
            k = GPS_CFG["lap_k"]
            gi = [int(np.argmax(sizes)), int(np.argmin(sizes))] + _rand_subset(len(dataset), 3, 9).tolist()
            worst, worst_norm, pad_ok = 0.0, 0.0, True
            for g in gi:
                d = dataset[g]; n = d.num_nodes
                A = np.zeros((n, n)); ei = d.edge_index.numpy(); A[ei[0], ei[1]] = 1; A[ei[1], ei[0]] = 1; np.fill_diagonal(A, 0)
                L = np.diag(A.sum(1)) - A
                m = min(n, k)
                V = d.EigVecs.double().numpy()[:, :m]; lam = d.EigVals.double().numpy()[0, :m, 0]
                worst = max(worst, float(np.abs(L @ V - V * lam[None, :]).max()))
                worst_norm = max(worst_norm, float(np.abs(np.linalg.norm(V, axis=0) - 1).max()))
                if n < k:
                    pad_ok &= bool(torch.isnan(d.EigVecs[:, n:]).all() and torch.isnan(d.EigVals[:, n:]).all())
            sub["L v = lambda v within 1e-5 on 5 real graphs (largest, smallest, 3 random)"] = worst < 1e-5
            sub["eigenvectors have unit L2 norm"] = worst_norm < 1e-5
            sub[f"graphs with fewer than {k} nodes are padded with NaN (smallest has {int(sizes.min())} nodes)"] = pad_ok
            set_seed(0)
            enc = LapPEDeepSet(k, GPS_CFG["lap_dim"], GPS_CFG["lap_layers"])
            b = Batch.from_data_list([dataset[g] for g in gi])
            enc.eval()
            with torch.no_grad():
                o_eval, o_eval2 = enc(b.EigVecs, b.EigVals), enc(b.EigVecs, b.EigVals)
                enc.train()
                torch.manual_seed(5); o_tr = enc(b.EigVecs, b.EigVals)
                torch.manual_seed(5); s = torch.rand(k); s = torch.where(s >= 0.5, torch.ones_like(s), -torch.ones_like(s))
                enc.eval(); o_manual = enc(b.EigVecs * s[None, :], b.EigVals)
                enc.train(); differs = sum(int(not torch.equal(enc(b.EigVecs, b.EigVals), o_eval)) for _ in range(10))
            sub["eval mode: no sign flip (two calls identical, output finite with NaN padding)"] = torch.equal(o_eval, o_eval2) and bool(torch.isfinite(o_eval).all())
            sub["training mode: one random sign per eigenvector (equals the eval output on sign-flipped eigenvectors)"] = torch.allclose(o_tr, o_manual, atol=1e-6) and differs >= 8
            det = dict(max_residual=worst, max_norm_error=worst_norm, train_calls_that_differ_from_eval=differs, graphs=gi)
            summ = f"max |Lv - lambda v| {worst:.1e}, norm error {worst_norm:.1e}, sign flips in training only ({differs}/10 training calls differ from eval)"
        else:
            ei_all, sl = dataset._data.edge_index, dataset.slices
            worst = 0.0
            for g in (0, 1, 2, 3, 50, 777, int(np.argmax(sizes))):
                e0, e1, n0, n1 = int(sl["edge_index"][g]), int(sl["edge_index"][g + 1]), int(sl["x"][g]), int(sl["x"][g + 1])
                worst = max(worst, float((rwse_reference(ei_all[:, e0:e1], n1 - n0, GPS_CFG["rwse_steps"]) - dataset._data.pestat_RWSE[n0:n1]).abs().max()))
            sub["RWSE (fast batched) equals the official routine on 7 real graphs (incl. the largest)"] = worst < 1e-5
            det = dict(max_diff=worst)
            summ = f"RWSE max difference {worst:.1e} (this dataset uses RWSE, no LapPE)"
        return _all(sub), dict(sub=sub, **det, summary=summ)
    if want(6): log.run(6, "positional encoding: LapPE eigen-equation and sign flips in training only (Peptides) / RWSE against the official routine (molhiv)", c6)

    def c7():
        counts = {arm: count_params(build_model(build_cfg(arm))) for arm in MAIN_ARMS}
        gps = counts["GPS_ema"]
        gap = gps - PUBLISHED["params"]
        pe_dim = GPS_CFG["lap_dim"] if GPS_CFG["node_pe"] == "lappe" else GPS_CFG["rwse_dim"]
        sub = {f"GPS within 0.1% of the published {PUBLISHED['params']:,}": abs(gap) <= 0.001 * PUBLISHED["params"],
               f"the difference is one atom-embedding row of width {GPS_CFG['dim_hidden'] - pe_dim} (OGB 1.3.6 'misc' chirality value)": gap == GPS_CFG["dim_hidden"] - pe_dim}
        for arm in MAIN_ARMS:
            if EXPECTED_PARAMS.get(arm):
                sub[f"{arm} equals the expected {EXPECTED_PARAMS[arm]:,}"] = counts[arm] == EXPECTED_PARAMS[arm]
        extra = counts["PairHGT"] - gps
        return _all(sub), dict(sub=sub, counts=counts, gps_minus_published=gap, gps_rel_diff=gap / PUBLISHED["params"], pairhgt_extra=extra, pairhgt_extra_pct=100 * extra / gps,
                               summary=f"GPS {gps:,} (published {PUBLISHED['params']:,}, {gap:+,} = {100 * gap / PUBLISHED['params']:+.3f}%), PairHGT {counts['PairHGT']:,} (+{extra:,}, +{100 * extra / gps:.2f}%)")
    if want(7): log.run(7, "parameter counts of both arms", c7)

    def c8():
        tl = make_loaders(train_ds, val_ds, test_ds, persistent=False, workers=0)[0]
        steps = len(tl)
        expect = 0.5 ** (1.0 / (2.0 * steps))
        e = EMA(nn.Linear(2, 2), EMA_DECAY)
        sub = {f"steps per epoch of the real training loader = {EXPECTED_STEPS_PER_EPOCH}": steps == STEPS_PER_EPOCH == EXPECTED_STEPS_PER_EPOCH,
               "EMA decay = 0.5 ** (1 / (2 * steps per epoch))": abs(EMA_DECAY - expect) < 1e-15,
               f"EMA decay rounds to {EXPECTED_EMA_DECAY_5DP}": round(EMA_DECAY, 5) == EXPECTED_EMA_DECAY_5DP,
               "half-life is 2 epochs": abs(EMA_DECAY ** (2 * steps) - 0.5) < 1e-9,
               "the EMA object uses this decay": e.decay == EMA_DECAY}
        return _all(sub), dict(sub=sub, steps=steps, decay=EMA_DECAY, molpcba_decay_half_life_epochs=float(math.log(0.5) / math.log(0.9995) / steps),
                               summary=f"{steps} steps/epoch, decay {EMA_DECAY:.6f}; the molpcba value 0.9995 would give a half-life of {math.log(0.5) / math.log(0.9995) / steps:.1f} epochs here")
    if want(8): log.run(8, "EMA decay from the real training loader", c8)

    # ======================= GPU checks =======================
    dev = DEVICE.type
    print(f"== GPU checks ({DATASET}, {ENV_INFO['gpu']}) ==")
    gb = 2 ** 30
    total_mem = torch.cuda.get_device_properties(0).total_memory if dev == "cuda" else float("nan")

    def cA2():
        sub = {}
        rc = build_cfg("PairHGT")
        set_seed(0)
        batch0 = next(iter(PyGDataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0))).to(DEVICE)
        nn_ = batch0.x.size(0)
        plan = PairPlan(batch0.batch, batch0.edge_index, rc["pair_cell_budget"])
        cat_nodes = torch.cat([ch.idx[ch.mask] for ch in plan.chunks])
        sub["every node is in exactly one chunk"] = torch.equal(torch.sort(cat_nodes).values, torch.arange(nn_, device=DEVICE))
        all_eid = torch.cat([ch.eid for ch in plan.chunks])
        sub["every bond belongs to exactly one chunk"] = torch.equal(torch.sort(all_eid).values, torch.arange(batch0.edge_index.size(1), device=DEVICE))
        sub["chunk round trip puts each value back on its node"] = torch.equal(cat_nodes[plan.inv], torch.arange(nn_, device=DEVICE))
        sub["chunks respect the pair-cell budget (or hold a single graph)"] = all(ch.B * ch.N * ch.N <= rc["pair_cell_budget"] or ch.B == 1 for ch in plan.chunks)
        hand = _graph_data(6, [(0, 1), (1, 2), (2, 3), (3, 4)])
        sp = model_buckets([_attach_spd(hand) if SPD_MODE == "cached" else hand])[0]
        far = N_SPD_BUCKETS - 1
        sub["hand-made graph: 0-4 is 4 hops, 1-3 is 2 hops, diagonal 0, isolated node = far, symmetric"] = int(sp[0, 4]) == 4 and int(sp[1, 3]) == 2 and int(sp[2, 2]) == 0 and int(sp[0, 5]) == far and np.array_equal(sp, sp.T)
        set_seed(0)
        tm = build_model(rc).to(DEVICE).eval()
        L0 = tm.layers[0]
        hd = torch.randn(3, 7, rc["dim_hidden"], device=DEVICE)
        mk = torch.arange(7, device=DEVICE)[None, :] < torch.tensor([7, 5, 3], device=DEVICE)[:, None]
        with torch.no_grad():
            s_, v_ = L0.scores(hd, None)
            mine = L0.mix(s_, v_, mk)
            ref = L0.self_attn(hd, hd, hd, key_padding_mask=~mk, need_weights=False)[0]
        sub["hand-written attention (no pair bias) equals nn.MultiheadAttention on real positions"] = float((mine - ref)[mk].abs().max()) < 1e-5
        n64 = 16 if SPD_MODE == "cached" else 128
        with torch.no_grad():
            set_seed(0)
            rc64 = dict(rc, pair_cell_budget=20_000 if SPD_MODE == "matmul" else 60_000)
            tm64 = build_model(rc64).to(DEVICE).double().eval()
            sb = _to64(next(iter(PyGDataLoader(train_ds[:n64], batch_size=n64, shuffle=False, num_workers=0))).to(DEVICE))
            n_chunks = len(PairPlan(sb.batch, sb.edge_index, rc64["pair_cell_budget"]).chunks)
            q = torch.randperm(sb.x.size(0), device=DEVICE)
            d64 = float((tm64(sb) - tm64(permute_nodes(sb, q))).abs().max())
            h = n64 // 2
            sa = _to64(next(iter(PyGDataLoader(train_ds[:h], batch_size=h, shuffle=False, num_workers=0))).to(DEVICE))
            sb_ = _to64(next(iter(PyGDataLoader(train_ds[h:n64], batch_size=n64 - h, shuffle=False, num_workers=0))).to(DEVICE))
            whole = tm64(sb)
            bi = float((whole - torch.cat([tm64(sa), tm64(sb_)])).abs().max())
            sy = sb.clone(); sy.y = torch.randn_like(sb.y)
            yi = float((whole - tm64(sy)).abs().max())
        sub[f"permuting the node order does not change the output (float64, eval, {n_chunks} chunks)"] = d64 < 1e-7 and n_chunks >= 2
        sub["batch independence (float64, eval): one batch equals two separate batches"] = bi < 1e-7
        sub["labels never enter the forward pass"] = yi < 1e-10
        # pair checkpointing: identical loss and gradients (float64, training mode, same random state)
        grads = {}
        for ck in (False, True):
            set_seed(0)
            m_ = build_model(dict(rc64, pair_checkpoint=ck)).to(DEVICE).double().train()
            torch.manual_seed(123); torch.cuda.manual_seed_all(123)
            loss_ = task_loss(m_(sb), sb.y.double())
            loss_.backward()
            grads[ck] = (float(loss_), torch.cat([p.grad.flatten() for p in m_.parameters() if p.grad is not None]))
        gdiff = float((grads[True][1] - grads[False][1]).abs().max())
        sub["pair checkpointing gives the same loss and gradients (float64, training mode with dropout)"] = abs(grads[True][0] - grads[False][0]) < 1e-12 and gdiff < 1e-10
        del tm64, m_
        tm.train()
        tm.zero_grad(set_to_none=True)
        task_loss(tm(batch0), batch0.y).backward()
        g_spd = float(tm.pair_spd.weight.grad.abs().sum())
        g_bias = float(tm.layers[0].bias_proj.weight.grad.abs().sum())
        gg = sum(float(p.grad.abs().sum()) for n_, p in tm.named_parameters() if ".gate_proj" in n_ and p.grad is not None)
        sub["gradients reach the pair embedding, the attention bias and the value gate"] = g_spd > 0 and g_bias > 0 and gg > 0
        with torch.no_grad():
            Lg = tm.layers[0]; Lg.eval()
            hd2 = torch.randn(3, 7, rc["dim_hidden"], device=DEVICE); p2 = torch.randn(3, 7, 7, rc["pair_dim"], device=DEVICE)
            s2, v2 = Lg.scores(hd2, p2)
            w0, b0 = Lg.gate_proj.weight.clone(), Lg.gate_proj.bias.clone()
            Lg.gate_proj.weight.zero_(); Lg.gate_proj.bias.fill_(40.0)
            gated = Lg.mix(s2, v2, mk, Lg.gate_proj(Lg.pair_ln(p2)).permute(0, 3, 1, 2))
            plain = Lg.mix(s2, v2, mk)
            Lg.gate_proj.weight.copy_(w0); Lg.gate_proj.bias.copy_(b0)
        sub["value gate: a saturated gate (sigmoid = 1) equals the ungated attention"] = float((gated - plain)[mk].abs().max()) < 1e-5
        sub["value gate at initialisation is sigmoid(2) = 0.88 (a near-identity multiplier, not a no-op)"] = abs(float(torch.sigmoid(b0).mean()) - 0.8808) < 1e-3
        sub["plain GPS has the GPS arm's parameter count"] = count_params(build_model(build_cfg("GPS_ema"))) == BASE_PARAMS_REPRO
        del tm
        return _all(sub), dict(sub=sub, perm_diff64=d64, batch_indep=bi, labels=yi, ckpt_grad_diff=gdiff, chunks_real_batch=len(plan.chunks),
                               summary=f"{sum(sub.values())}/{len(sub)} pair-channel tests; permutation {d64:.1e}, batch independence {bi:.1e}, checkpointing gradient difference {gdiff:.1e}")
    if want("A2"): log.run("A2", "pair-channel unit tests kept from the molpcba debug cell (+ checkpointing equivalence)", cA2, dev)

    def c9():
        sub, per_arm = {}, {}
        tr_sel, va_sel, te_sel = _rand_subset(len(train_ds), 256, 1), _eval_subset(val_ds, 256, 2), _eval_subset(test_ds, 256, 3)
        sub_tr, sub_va, sub_te = train_ds[tr_sel], val_ds[va_sel], test_ds[te_sel]
        for arm in MAIN_ARMS:
            rc_d = dict(build_cfg(arm), max_epoch=2, warmup_epochs=0)
            dl = make_loaders(sub_tr, sub_va, sub_te, persistent=False)
            cl = CountingLoader(dl[2]); dl_c = (dl[0], dl[1], cl)
            dbg = CHECKPOINT_DIR / f"_debug_testonce_{arm}"
            shutil.rmtree(dbg, ignore_errors=True)
            try:
                res = run_seed(0, dl_c, rc_d, dbg, val_idx=VAL_IDX[va_sel], test_idx=TEST_IDX[te_sel])
                a = {}
                a["2-epoch run on 256 graphs finished, validation score finite"] = res["status"] == "finished" and res["epochs_done"] == 2 and math.isfinite(res["best"]["val_metric"])
                a["0 test passes during training"] = cl.n == 0
                a["test history is NaN before final_test"] = all(x != x for x in res["history"]["test_metric"]) and all(x != x for x in res["history"]["ema_test_metric"])
                a["best.pt, best_ema.pt, last.pt, progress.json, best_preds.npz written"] = all((dbg / fn).exists() for fn in ("best.pt", "best_ema.pt", "last.pt", "progress.json", "best_preds.npz"))
                a["no test outputs exist before final_test"] = "test_pred" not in np.load(dbg / "best_preds.npz").files
                try:
                    final_test(0, dl_c, dict(rc_d, pair_dropout=rc_d["pair_dropout"] + 0.05), dbg)
                    a["final_test refuses a different configuration"] = False
                except (AssertionError, RuntimeError):
                    a["final_test refuses a different configuration"] = cl.n == 0
                fin = final_test(0, dl_c, rc_d, dbg, val_idx=VAL_IDX[va_sel], test_idx=TEST_IDX[te_sel])
                a["exactly 2 test passes in final_test (raw + EMA)"] = cl.n == 2 and fin["test_passes"] == 2
                fin2 = final_test(0, dl_c, rc_d, dbg)
                a["a second final_test call does not evaluate test again"] = cl.n == 2 and fin2["test_evaluated_at"] == fin["test_evaluated_at"]
                pj = json.load(open(dbg / "progress.json"))
                a["progress.json: test filled only at the selected epoch"] = pj["final"]["raw"]["test_metric"] == pj["best"]["test_metric"] and sum(x is not None for x in pj["history"]["test_metric"]) == 1
                d = np.load(dbg / "best_preds.npz")
                a["saved outputs have shape (graphs, tasks)"] = d["val_pred"].shape == (len(sub_va), T) and d["test_pred"].shape == (len(sub_te), T)
                res2 = run_seed(0, dl_c, rc_d, dbg, val_idx=VAL_IDX[va_sel], test_idx=TEST_IDX[te_sel])
                pj2 = json.load(open(dbg / "progress.json"))
                a["a restart after the end resumes and keeps the final result"] = res2["resumed_from"] == 2 and pj2["final"]["raw"]["test_metric"] == pj2["best"]["test_metric"] and cl.n == 2
                try:
                    run_seed(0, dl_c, dict(rc_d, pair_dropout=rc_d["pair_dropout"] + 0.05), dbg)
                    a["the identity check refuses a different configuration"] = False
                except RuntimeError:
                    a["the identity check refuses a different configuration"] = True
                per_arm[arm] = dict(test_iterations=cl.n, val_metric=res["best"]["val_metric"], test_metric=fin["raw"]["test_metric"])
                sub.update({f"{arm}: {k}": v for k, v in a.items()})
            finally:
                shutil.rmtree(dbg, ignore_errors=True)
        return _all(sub), dict(sub=sub, per_arm=per_arm, summary="; ".join(f"{a}: test loader iterated {v['test_iterations']} times, all in final_test" for a, v in per_arm.items()))
    if want(9): log.run(9, "test once: 0 test passes in a 2-epoch run on 256 graphs, exactly 2 in final_test (both arms)", c9, dev)

    def c10():
        sub, per_arm = {}, {}
        tr_sel, va_sel = _rand_subset(len(train_ds), 320, 4), _eval_subset(val_ds, 64, 5)
        sub_tr, sub_va = train_ds[tr_sel], val_ds[va_sel]
        def fresh():
            return make_loaders(sub_tr, sub_va, sub_va, persistent=False, batch_size=8)       # a new process would build new loaders and workers
        from torch.nn.attention import sdpa_kernel, SDPBackend
        prev_det = torch.are_deterministic_algorithms_enabled()
        mode = "deterministic kernels"
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            torch.use_deterministic_algorithms(True, warn_only=True); mode = "deterministic kernels (warn only)"
        try:
            with sdpa_kernel(SDPBackend.MATH):
                for arm in MAIN_ARMS:
                    rc_d = dict(build_cfg(arm), max_epoch=2, warmup_epochs=0, batch_size=8)
                    dA, dB = CHECKPOINT_DIR / f"_debug_resumeA_{arm}", CHECKPOINT_DIR / f"_debug_resumeB_{arm}"
                    for d_ in (dA, dB):
                        shutil.rmtree(d_, ignore_errors=True)
                    try:
                        A = run_seed(0, fresh(), rc_d, dA, return_state=True)                     # uninterrupted: 2 epochs of 40 steps
                        run_seed(0, fresh(), rc_d, dB, stop_after_epochs=1)                        # epoch 1, then the process "ends"
                        SIMULATE_CRASH["at_step"] = 30
                        crashed = False
                        try:
                            run_seed(0, fresh(), rc_d, dB)                                         # resumes, then a power cut after 30 steps of epoch 2
                        except SimulatedPowerCut:
                            crashed = True
                        SIMULATE_CRASH["at_step"] = None
                        Bres = run_seed(0, fresh(), rc_d, dB, return_state=True)                   # restart: resumes from the end of epoch 1
                        mA, mB = A["model"].state_dict(), Bres["model"].state_dict()
                        w_eq = all(torch.equal(mA[k], mB[k]) for k in mA)
                        e_eq = all(torch.equal(A["ema"].shadow[k], Bres["ema"].shadow[k]) for k in A["ema"].shadow)
                        oA, oB = A["optimizer"].state_dict()["state"], Bres["optimizer"].state_dict()["state"]
                        o_eq = all(torch.equal(oA[i][k], oB[i][k]) for i in oA for k in oA[i] if torch.is_tensor(oA[i][k]))
                        hA, hB = A["history"], Bres["history"]
                        h_eq = all(np.array_equal(np.array(_nanify(hA[k])), np.array(_nanify(hB[k])), equal_nan=True) for k in HIST_KEYS if k not in TIMING_KEYS)
                        wdiff = max(float((mA[k].double() - mB[k].double()).abs().max()) for k in mA if mA[k].dtype.is_floating_point)
                        a = {"the simulated power cut happened after 30 steps of epoch 2": crashed,
                             "resumed run resumed from the end of epoch 1": Bres["resumed_from"] == 1,
                             "weights bit-identical to the uninterrupted run": w_eq, "EMA state bit-identical": e_eq, "optimizer state bit-identical": o_eq,
                             "history bit-identical (all keys except timing and temperature)": h_eq}
                        per_arm[arm] = dict(max_weight_diff=wdiff, val=hB["val_metric"])
                        sub.update({f"{arm}: {k}": v for k, v in a.items()})
                    finally:
                        SIMULATE_CRASH["at_step"] = None
                        for d_ in (dA, dB):
                            shutil.rmtree(d_, ignore_errors=True)
        finally:
            torch.use_deterministic_algorithms(prev_det)
        return _all(sub), dict(sub=sub, per_arm=per_arm, mode=mode, steps_per_epoch=40, summary=f"{mode}, math attention kernel; " + "; ".join(f"{a}: max weight difference {v['max_weight_diff']:.1e}" for a, v in per_arm.items()))
    if want(10): log.run(10, "save, restart and resume after a power cut 30 steps into an epoch gives bit-identical weights and history (both arms)", c10, dev)

    def c11():
        sub, per_arm = {}, {}
        # Can the model fit a small set? 256 graphs, 20 epochs of batch 8 (640 steps), AdamW at a constant lr of 1e-3 (Adam's standard rate), the
        # same for every dataset and arm. (A first version used the recipe lr, 3e-4 or 1e-4, for 160 steps: Adam moves a weight by at most about lr per
        # step, so the logits could move by about 0.05, not enough even to learn the class rates. That measured the step budget, not learning.)
        sel = _rand_subset(len(train_ds), 256, 6)
        for arm in MAIN_ARMS:
            rc_d = dict(build_cfg(arm), batch_size=8)
            set_seed(0)
            m = build_model(rc_d).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=rc_d["weight_decay"])
            tl = make_loaders(train_ds[sel], val_ds[:8], test_ds[:8], persistent=True, batch_size=8)[0]
            tl.sampler.seed = 0
            losses = []
            for ep in range(20):
                tl.sampler.set_epoch(ep)
                losses.append(train_epoch(m, tl, opt, rc_d)["loss"])
            del m, opt, tl
            ratio = losses[-1] / losses[0]
            per_arm[arm] = dict(first=losses[0], last=losses[-1], ratio=ratio, curve=losses)
            sub[f"{arm}: training loss falls by at least 50% (last / first <= 0.5)"] = ratio <= 0.5
        return _all(sub), dict(sub=sub, per_arm=per_arm, setup="256 training graphs, 20 epochs, batch 8 (32 steps per epoch, 640 steps), AdamW at a constant learning rate of 1e-3, recipe dropout and weight decay",
                               summary="; ".join(f"{a}: {v['first']:.4f} -> {v['last']:.4f} ({100 * (1 - v['ratio']):.0f}% lower)" for a, v in per_arm.items()))
    if want(11): log.run(11, "learning sanity: training loss on 256 graphs over 20 epochs (both arms)", c11, dev)

    def c12():
        order = np.argsort(-sizes, kind="stable")[: CFG["batch_size"]]
        worst = Batch.from_data_list([dataset[int(g)] for g in order]).to(DEVICE)
        cells = int((sizes[order].astype(np.int64) ** 2).sum())
        def measure(rc_m):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            set_seed(0)
            m = build_model(rc_m).to(DEVICE).train()
            opt = torch.optim.AdamW(m.parameters(), lr=rc_m["base_lr"])
            try:
                _sync(); t0 = time.time()
                train_step(m, worst, worst.y, opt, rc_m)
                _sync(); dt = time.time() - t0
                r = dict(ok=True, peak_alloc_gib=torch.cuda.max_memory_allocated() / gb, peak_reserved_gib=torch.cuda.max_memory_reserved() / gb, step_s=dt)
            except torch.cuda.OutOfMemoryError:
                r = dict(ok=False, peak_alloc_gib=None, peak_reserved_gib=None, step_s=None)
            del m, opt
            torch.cuda.empty_cache()
            r["free_share"] = (1 - r["peak_reserved_gib"] * gb / total_mem) if r["ok"] else None
            r["fits_15pct_free"] = bool(r["ok"] and r["free_share"] >= 0.15)
            return r
        res = {"GPS_ema": measure(build_cfg("GPS_ema"))}
        cands = [(False, 1_000_000), (True, 1_000_000), (True, 2_000_000), (True, 4_000_000)]
        for ck, bud in cands:
            res[f"PairHGT ckpt={ck} budget={bud:,}"] = measure(dict(build_cfg("PairHGT"), pair_checkpoint=ck, pair_cell_budget=bud))
        fit = [(ck, bud) for ck, bud in cands if res[f"PairHGT ckpt={ck} budget={bud:,}"]["fits_15pct_free"]]
        if (False, 1_000_000) in fit:
            choice = (False, 1_000_000)                     # the molpcba setting, no recomputation needed
        elif fit:
            choice = min(fit, key=lambda c: res[f"PairHGT ckpt={c[0]} budget={c[1]:,}"]["step_s"])
        else:
            choice = None
        configured = (bool(PAIR_CHECKPOINT), int(PAIR_CELL_BUDGET))
        adopted = False
        if choice is not None and choice != configured and adopt_memory_choice:
            globals()["PAIR_CHECKPOINT"], globals()["PAIR_CELL_BUDGET"] = choice
            globals()["CFG"] = build_cfg(ARM)
            adopted = True
        report["choices"]["memory"] = dict(configured=configured, measured_choice=choice, adopted=adopted)
        sub = {"GPS + EMA fits the worst batch with at least 15% of GPU memory free": res["GPS_ema"]["fits_15pct_free"],
               "PairHGT fits the worst batch with at least 15% free in at least one setting": choice is not None,
               "the settings cell uses the measured choice": choice == (bool(PAIR_CHECKPOINT), int(PAIR_CELL_BUDGET))}
        ch_txt = f"checkpointing {choice[0]}, budget {choice[1]:,}" if choice else "none"
        return _all(sub), dict(sub=sub, worst_batch=dict(graphs=len(order), nodes=int(sizes[order].sum()), min_size=int(sizes[order].min()), pair_cells=cells),
                               total_gib=total_mem / gb, results=res, choice=choice, adopted=adopted,
                               summary=f"worst batch {len(order)} graphs >= {int(sizes[order].min())} nodes, {cells / 1e6:.1f} M pair cells; GPS peak {res['GPS_ema']['peak_reserved_gib']:.2f} GiB; "
                                       f"PairHGT choice: {ch_txt}" + (" (adopted for this session)" if adopted else ""))
    if want(12): log.run(12, "memory: one forward and backward pass of the worst batch (both arms), pair cell budget and checkpointing chosen from it", c12, dev)

    def c13():
        per_arm = {}
        for arm in MAIN_ARMS:
            rc_p = build_cfg(arm)
            tl, vl, _ = make_loaders(train_ds, val_ds, test_ds, persistent=True)
            set_seed(0)
            m = build_model(rc_p).to(DEVICE)
            opt, _s = make_opt_sched(m, rc_p)
            for g_ in opt.param_groups:
                g_["lr"] = rc_p["base_lr"]
            ema = EMA(m, EMA_DECAY)
            tl.sampler.seed = 0
            n_warm, n_time, done, ep = 10, 200, 0, 0
            torch.cuda.reset_peak_memory_stats()
            t_start = None
            while done < n_warm + n_time:
                tl.sampler.set_epoch(ep); ep += 1
                m.train()
                for batch in tl:
                    if done == n_warm:
                        _sync(); t_start = time.time()
                    batch = batch.to(DEVICE, non_blocking=True)
                    if train_step(m, batch, batch.y, opt, rc_p) is not None:
                        ema.update()
                    done += 1
                    if done >= n_warm + n_time:
                        break
            _sync(); t_step = (time.time() - t_start) / n_time
            _sync(); t0 = time.time(); evaluate(m, vl); _sync(); t_val = time.time() - t0
            _sync(); t0 = time.time(); evaluate(ema.averaged(m), vl); _sync(); t_val_ema = time.time() - t0
            peak = torch.cuda.max_memory_reserved() / gb
            s_epoch = STEPS_PER_EPOCH * t_step + t_val + t_val_ema
            per_arm[arm] = dict(step_s=t_step, train_s_per_epoch=STEPS_PER_EPOCH * t_step, val_raw_s=t_val, val_ema_s=t_val_ema, s_per_epoch=s_epoch,
                                hours_per_seed=s_epoch * GPS_EPOCHS / 3600, hours_5_seeds=5 * s_epoch * GPS_EPOCHS / 3600, peak_reserved_gib=peak,
                                pair_checkpoint=rc_p["pair_checkpoint"] if arm == "PairHGT" else None, pair_cell_budget=rc_p["pair_cell_budget"] if arm == "PairHGT" else None)
            del m, opt, ema, tl, vl
            torch.cuda.empty_cache()
        tot = sum(v["hours_5_seeds"] for v in per_arm.values())
        ok = all(math.isfinite(v["s_per_epoch"]) for v in per_arm.values())
        report["choices"]["cost"] = per_arm
        return ok, dict(per_arm=per_arm, total_hours_both_arms_5_seeds=tot, method="10 warm-up steps, then 200 timed training steps through the real loader (recipe batch, workers, EMA update), "
                        "one validation pass with raw and one with EMA weights; s/epoch = steps/epoch x s/step + both validation passes",
                        summary="; ".join(f"{a}: {v['step_s'] * 1000:.0f} ms/step, {v['s_per_epoch']:.0f} s/epoch, {v['hours_per_seed']:.2f} h/seed" for a, v in per_arm.items()) + f"; both arms x 5 seeds {tot:.1f} h")
    if want(13): log.run(13, "cost probe: 200 training steps and one validation pass (raw + EMA), seconds per epoch and hours per seed (both arms)", c13, dev)

    report["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["seconds_total"] = round(time.time() - t_all, 1)
    report["settings"] = dict(pair_cell_budget=int(PAIR_CELL_BUDGET), pair_checkpoint=bool(PAIR_CHECKPOINT), ema_decay=EMA_DECAY, steps_per_epoch=STEPS_PER_EPOCH)
    atomic_json_dump(_clean(report), DEBUG_DIR / "debug_report.json")
    n_pass = sum(r["passed"] for r in log.rows)
    print(f"\nDEBUG: {n_pass}/{len(log.rows)} checks passed in {report['seconds_total']:.0f} s. Report: {DEBUG_DIR / 'debug_report.json'}")
    if write_prereg_files and n_pass == len(log.rows):
        report["prereg"] = {arm: write_prereg(arm) for arm in MAIN_ARMS}
    return report

if RUN_DEBUG_FIRST:
    DEBUG_REPORT = run_debug()
    DEBUG_OK = all(r["passed"] for r in DEBUG_REPORT["checks"])
else:
    DEBUG_OK = True
    print("RUN_DEBUG_FIRST is False: debug checks skipped.")
