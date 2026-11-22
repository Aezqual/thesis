# --- Dataset access (official loaders and splits), positional encodings (RWSE or LapPE, cached), shortest-path buckets (cached for Peptides), loaders ---
import builtins, contextlib
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path as csgraph_shortest_path

@contextlib.contextmanager
def answer_yes():
    """Any y/N prompt from a dataset loader is answered 'y', so an unattended run cannot hang on input()."""
    old = builtins.input
    builtins.input = lambda *a, **k: "y"
    try:
        yield
    finally:
        builtins.input = old

class GraphList(InMemoryDataset):
    """The official train, validation and test graphs of an LRGB dataset in ONE collated storage (train, then validation, then test),
    so the rest of the notebook indexes it like an OGB dataset (dataset[split_idx['train']])."""
    def __init__(self, data_list):
        super().__init__(None)
        self._data, self.slices = self.collate(data_list)

def prepare_data_root():
    """Kaggle only: reuse an attached copy of the dataset folder (read-only input) instead of downloading it."""
    target = DATA_DIR / DATA_SUBDIR
    if not IS_KAGGLE or target.exists():
        return
    for cand in Path("/kaggle/input").glob(f"**/{target.name}"):
        if cand.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(cand, target, dirs_exist_ok=True, copy_function=shutil.copyfile)
            print(f"Reused the attached dataset copy {cand}")
            return
    print(f"No attached copy of {target.name}; the official loader will download it (Internet must be ON).")

def load_dataset():
    """Official loader and official split. Returns (dataset, split_idx), split_idx['train' | 'valid' | 'test'] as LongTensors."""
    prepare_data_root()
    try:
        with answer_yes():
            if GPS_CFG["loader"] == "ogb":
                ds = PygGraphPropPredDataset(name=DATASET, root=str(DATA_DIR / "ogb"))          # scaffold split of OGB
                split = {k: torch.as_tensor(v, dtype=torch.long) for k, v in ds.get_idx_split().items()}
            else:
                parts = {s: LRGBDataset(root=str(DATA_DIR / "lrgb"), name=LRGB_NAME, split=s) for s in ("train", "val", "test")}   # official LRGB split
                ds = GraphList([d for s in ("train", "val", "test") for d in parts[s]])
                c = np.cumsum([0] + [len(parts[s]) for s in ("train", "val", "test")])
                split = dict(train=torch.arange(c[0], c[1]), valid=torch.arange(c[1], c[2]), test=torch.arange(c[2], c[3]))
                del parts
    except Exception as e:
        raise RuntimeError(f"Dataset load failed (Internet must be ON for the first run). Original error: {e}")
    ds._data.y = ds._data.y.float()        # labels / targets as float32 (NaN = unlabelled)
    ds._data_list = None
    return ds, split

def rwse_reference(edge_index, n, steps=16):
    """Official get_rw_landing_probs for ONE graph (used only to test the fast batched version)."""
    A = torch.zeros(n, n)
    A.index_put_((edge_index[0], edge_index[1]), torch.ones(edge_index.size(1)), accumulate=True)
    deg = A.sum(1)
    deg_inv = deg.pow(-1.0)
    deg_inv.masked_fill_(deg_inv == float("inf"), 0)
    P = torch.diag(deg_inv) @ A
    Pk, out = P.clone(), []
    for _ in range(steps):
        out.append(torch.diagonal(Pk))
        Pk = Pk @ P
    return torch.stack(out, dim=1)

def compute_rwse_all(dataset, steps=16, budget=3_000_000):
    """Diagonals of P^1..P^steps (P = D^-1 A) for every node of every graph, batched in size-sorted padded chunks (molpcba code)."""
    data, sl = dataset._data, dataset.slices
    nptr, eptr = sl["x"], sl["edge_index"]
    G = nptr.numel() - 1
    n_nodes = nptr[1:] - nptr[:-1]
    order = torch.argsort(n_nodes)
    ns = n_nodes[order].tolist()
    ep = eptr.tolist()
    ei = data.edge_index                    # per-graph LOCAL node ids inside the collated storage
    out = torch.zeros(int(nptr[-1]), steps)
    pbar = tqdm(total=G, desc="RWSE", mininterval=5, leave=False)
    pos = 0
    while pos < G:
        end = pos + 1
        while end < G and (end + 1 - pos) * ns[end] ** 2 <= budget:
            end += 1
        gs = order[pos:end]
        B, nm = end - pos, ns[end - 1]
        gl = gs.tolist()
        parts = [ei[:, ep[g]:ep[g + 1]] for g in gl]
        counts = torch.tensor([ep[g + 1] - ep[g] for g in gl])
        E = torch.cat(parts, dim=1)
        bi = torch.repeat_interleave(torch.arange(B), counts)
        A = torch.zeros(B, nm, nm)
        A.index_put_((bi, E[0], E[1]), torch.ones(E.size(1)), accumulate=True)
        P = A / A.sum(2, keepdim=True).clamp(min=1.0)
        Pk, R = P, torch.zeros(B, nm, steps)
        for k in range(steps):
            R[:, :, k] = torch.diagonal(Pk, dim1=1, dim2=2)
            Pk = torch.bmm(Pk, P)
        lens = n_nodes[gs]
        mask = torch.arange(nm)[None, :] < lens[:, None]
        idx = (nptr[gs][:, None] + torch.arange(nm)[None, :])[mask]
        out[idx] = R[mask]
        pbar.update(B)
        pos = end
    pbar.close()
    return out

def lap_pe_one(ei, n, k):
    """Official compute_posenc_stats for LapPE with laplacian_norm 'none' and eigvec_norm 'L2' (graphgps/transform/posenc_stats.py):
    L = D - A of the undirected graph without self loops, in float32 (get_laplacian's default dtype), np.linalg.eigh, the k smallest
    eigenpairs, eigenvalues clamped at 0, L2-normalised eigenvectors, NaN padding when the graph has fewer than k nodes.
    ei: (2, E) numpy array of LOCAL node ids. Returns EigVecs (n, k) and EigVals (n, k, 1), float32."""
    A = np.zeros((n, n), dtype=np.float32)
    if ei.shape[1]:
        A[ei[0], ei[1]] = 1.0
        A[ei[1], ei[0]] = 1.0                      # to_undirected (coalesced: a repeated bond counts once)
    np.fill_diagonal(A, 0.0)                        # get_laplacian removes self loops
    L = np.diag(A.sum(1)) - A
    evals, evects = np.linalg.eigh(L)
    idx = evals.argsort()[:k]
    evals, evects = evals[idx], np.real(evects[:, idx])
    evals = torch.from_numpy(np.real(evals)).clamp_min(0)
    evects = torch.from_numpy(evects).float()
    evects = evects / evects.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
    if n < k:
        evects = F.pad(evects, (0, k - n), value=float("nan"))
        evals = F.pad(evals, (0, k - n), value=float("nan"))
    return evects, evals.float().unsqueeze(0).repeat(n, 1).unsqueeze(2)

def compute_lappe_all(dataset, k):
    data, sl = dataset._data, dataset.slices
    nptr, eptr = sl["x"].tolist(), sl["edge_index"].tolist()
    ei = data.edge_index.numpy()
    vecs, vals = torch.empty(nptr[-1], k), torch.empty(nptr[-1], k, 1)
    for g in tqdm(range(len(nptr) - 1), desc="LapPE", mininterval=10, leave=False):
        n0, n1 = nptr[g], nptr[g + 1]
        v, l = lap_pe_one(ei[:, eptr[g]:eptr[g + 1]], n1 - n0, k)
        vecs[n0:n1], vals[n0:n1] = v, l
    return vecs, vals

def spd_bucket_ids(ei, n, edges):
    """All-pairs shortest-path lengths of ONE graph (unweighted breadth-first search, scipy csgraph), mapped to bucket ids:
    bucket b holds distances in [edges[b], edges[b + 1]); the last bucket holds every distance >= edges[-1] AND disconnected pairs. (n, n) int8."""
    if ei.shape[1]:
        A = csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
        D = csgraph_shortest_path(A, method="D", directed=False, unweighted=True)
    else:
        D = np.full((n, n), np.inf)
        np.fill_diagonal(D, 0.0)
    return (np.searchsorted(np.asarray(edges, dtype=np.float64), D, side="right") - 1).astype(np.int8)

def compute_spd_all(dataset, edges):
    """Bucket matrices of all graphs, flattened row-major and concatenated (int8), with per-graph offsets (G + 1)."""
    data, sl = dataset._data, dataset.slices
    nptr, eptr = sl["x"].tolist(), sl["edge_index"].tolist()
    ns = np.diff(np.asarray(nptr, dtype=np.int64))
    off = np.concatenate([[0], np.cumsum(ns * ns)])
    flat = np.empty(int(off[-1]), dtype=np.int8)
    ei = data.edge_index.numpy()
    for g in tqdm(range(len(ns)), desc="shortest paths", mininterval=10, leave=False):
        flat[off[g]:off[g + 1]] = spd_bucket_ids(ei[:, eptr[g]:eptr[g + 1]], int(ns[g]), edges).ravel()
    return torch.from_numpy(flat), torch.from_numpy(off)

CACHE_FEATURES = not IS_KAGGLE      # recomputing on Kaggle takes about a minute and keeps the output folder small

def _cached(path, key, compute, what):
    got = safe_torch_load(path) if CACHE_FEATURES and path.exists() else None
    if got is not None and got.get("key") == key:
        print(f"{what} loaded from cache ({path.name})")
        return got["value"]
    t0 = time.time()
    value = compute()
    print(f"{what} computed in {time.time() - t0:.0f}s")
    if CACHE_FEATURES:
        safe_torch_save(dict(key=key, value=value), path)
    return value

def attach_features(dataset):
    """Adds the positional encoding of the recipe (pestat_RWSE, or EigVecs + EigVals) and, for the cached shortest-path mode, the bucket
    matrices (spd, int8, one n x n block per graph) and each node's local index (lid) to the collated storage, as the official
    pre_transform_in_memory does for the encodings. Integer features are shrunk to small dtypes; the model casts back to long."""
    data, sl = dataset._data, dataset.slices
    nptr = sl["x"]
    key = dict(dataset=DATASET, n_nodes=int(nptr[-1]), n_edges=int(sl["edge_index"][-1]), n_graphs=int(nptr.numel() - 1))
    if GPS_CFG["node_pe"] == "rwse":
        st = GPS_CFG["rwse_steps"]
        data.pestat_RWSE = _cached(CACHE_DIR / f"rwse_{DS_TAG}_k{st}.pt", dict(key, steps=st), lambda: compute_rwse_all(dataset, steps=st), "RWSE")
        sl["pestat_RWSE"] = nptr
    elif GPS_CFG["node_pe"] == "lappe":
        k = GPS_CFG["lap_k"]
        data.EigVecs, data.EigVals = _cached(CACHE_DIR / f"lappe_{DS_TAG}_k{k}.pt", dict(key, k=k, norm="none", eigvec_norm="L2", dtype="float32"),
                                             lambda: compute_lappe_all(dataset, k), "LapPE")
        sl["EigVecs"] = nptr
        sl["EigVals"] = nptr
    if SPD_MODE == "cached":
        flat, off = _cached(CACHE_DIR / f"spd_{DS_TAG}_{len(SPD_BUCKET_EDGES)}buckets.pt", dict(key, edges=list(SPD_BUCKET_EDGES)),
                            lambda: compute_spd_all(dataset, SPD_BUCKET_EDGES), "shortest-path buckets")
        data.spd, sl["spd"] = flat, off
        counts = nptr[1:] - nptr[:-1]
        data.lid = (torch.arange(int(nptr[-1])) - torch.repeat_interleave(nptr[:-1], counts)).to(torch.int16)
        sl["lid"] = nptr
    data.x = data.x.to(torch.int16)
    data.edge_attr = data.edge_attr.to(torch.int8)
    dataset._data_list = None
    return dataset

class EpochShuffleSampler(torch.utils.data.Sampler):
    """shuffle=True, but the order of epoch e depends only on (seed, e). A resumed run therefore sees exactly the batches the
    uninterrupted run would have seen, and the loader never draws from the global random state (dropout uses it)."""
    def __init__(self, n, seed=0):
        self.n, self.seed, self.epoch = int(n), int(seed), 0
    def set_epoch(self, epoch):
        self.epoch = int(epoch)
    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(1_000_003 * self.seed + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist())
    def __len__(self):
        return self.n

def make_loaders(train_ds, val_ds, test_ds, persistent=True, workers=None, batch_size=None):
    """Recipe batch size, train shuffled per epoch (EpochShuffleSampler), pin_memory. Every loader has its own generator, so creating a
    loader or its workers does not consume the global random state. Eval loaders use workers only on Linux / Kaggle (as in molpcba)."""
    w = NUM_WORKERS if workers is None else workers
    kw = dict(batch_size=int(batch_size or CFG["batch_size"]), pin_memory=(DEVICE.type == "cuda"))
    train = PyGDataLoader(train_ds, sampler=EpochShuffleSampler(len(train_ds)), num_workers=w, persistent_workers=(persistent and w > 0),
                          generator=torch.Generator().manual_seed(0), **kw)
    we = w if (IS_KAGGLE or os.name != "nt") else 0
    val = PyGDataLoader(val_ds, shuffle=False, num_workers=we, persistent_workers=(persistent and we > 0), generator=torch.Generator().manual_seed(0), **kw)
    test = PyGDataLoader(test_ds, shuffle=False, num_workers=we, persistent_workers=(persistent and we > 0), generator=torch.Generator().manual_seed(0), **kw)
    return train, val, test

_SMILES = []
def load_smiles():
    """SMILES strings from OGB's mapping file (molhiv only; used to label the most confident mistakes in the analysis); None if unavailable."""
    if _SMILES:
        return _SMILES[0]
    try:
        p = DATA_DIR / DATA_SUBDIR / "mapping" / "mol.csv.gz"
        _SMILES.append(pd.read_csv(p)["smiles"].tolist() if (GPS_CFG["loader"] == "ogb" and p.exists()) else None)
    except Exception:
        _SMILES.append(None)
    return _SMILES[0]

t0 = time.time()
dataset, split_idx = load_dataset()
attach_features(dataset)
train_ds, val_ds, test_ds = dataset[split_idx["train"]], dataset[split_idx["valid"]], dataset[split_idx["test"]]
VAL_IDX, TEST_IDX = np.asarray(split_idx["valid"]), np.asarray(split_idx["test"])
STEPS_PER_EPOCH = math.ceil(len(train_ds) / CFG["batch_size"])               # = len(train loader) (drop_last is False)
EMA_DECAY = 0.5 ** (1.0 / (EMA_HALF_LIFE_EPOCHS * STEPS_PER_EPOCH))          # half-life of EMA_HALF_LIFE_EPOCHS epochs
print(f"{DATASET}: graphs total {len(dataset):,} | train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,} | ready in {time.time()-t0:.0f}s")
print(f"steps/epoch: train {STEPS_PER_EPOCH}, val {math.ceil(len(val_ds)/CFG['batch_size'])}, test {math.ceil(len(test_ds)/CFG['batch_size'])} | "
      f"EMA decay {EMA_DECAY:.6f} (half-life {EMA_HALF_LIFE_EPOCHS:g} epochs = {EMA_HALF_LIFE_EPOCHS * STEPS_PER_EPOCH:.0f} steps)")
