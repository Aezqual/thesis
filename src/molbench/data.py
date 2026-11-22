"""Official OGB CSV input -> compact, resumable caches. No molecule is dropped."""
from __future__ import annotations

import gc
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DATASETS, SCHEMA, Budget, assert_split_integrity, digest, file_digest, json_read, json_write

FP_VIEWS = (2048, 2048, 167)
FP_DIM = sum(FP_VIEWS)
PATH_LIMIT = 128
ATOM_DIMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)
BOND_DIMS = (5, 6, 2)


from .session_restore import require_restore

def npy_writer(path, shape, dtype):
    path = Path(path)
    if path.exists():
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != tuple(shape) or arr.dtype != np.dtype(dtype):
            raise ValueError(f"Incompatible partial cache: {path}")
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def official_raw(dataset, download_root, budget):
    """Resolve metadata from the installed OGB package; use its official archive."""
    import ogb
    root = Path(download_root) / dataset
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "raw_location.json"
    if marker.exists():
        raw_parent = root / json_read(marker)["relative_path"]
        if (raw_parent / "raw/num-node-list.csv.gz").exists():
            return raw_parent, json_read(marker)["inverse_edges"]
    metadata = pd.read_csv(Path(ogb.__file__).parent / "graphproppred/master.csv", index_col=0)
    if dataset not in metadata:
        raise ValueError(f"{dataset} missing from installed OGB metadata")
    entry = metadata[dataset]
    url = str(entry["url"])
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    inverse = str(entry["add_inverse_edge"]).lower() == "true"
    archive = root / "official.zip"
    if not archive.exists():
        budget.check(120)
        print(f"Downloading official OGB archive for {dataset}", flush=True)
        tmp = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as target:
            while True:
                budget.check(45)
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                target.write(block)
        os.replace(tmp, archive)
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            budget.check(30)
            destination = (root / item.filename).resolve()
            if not destination.is_relative_to(root.resolve()) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe path or symbolic link in dataset archive")
            if not destination.exists() or (not item.is_dir() and destination.stat().st_size != item.file_size):
                zf.extract(item, root)
    candidates = list(root.glob("*/raw/num-node-list.csv.gz"))
    if len(candidates) != 1:
        raise RuntimeError(f"Unexpected OGB archive layout: {candidates}")
    raw_parent = candidates[0].parent.parent
    json_write(marker, {"relative_path": str(raw_parent.relative_to(root)), "inverse_edges": inverse,
                        "url": url, "archive_sha256": file_digest(archive)})
    return raw_parent, inverse


def copy_csv_to_npy(src, dst, shape, dtype, budget, inverse=False):
    """Idempotent stage: a killed stage may repeat, completed stages are reused."""
    marker = Path(str(dst) + ".done.json")
    if marker.exists():
        arr = np.load(dst, mmap_mode="r")
        if arr.shape != tuple(shape) or arr.dtype != np.dtype(dtype):
            raise ValueError(f"Cache shape/type mismatch in {dst}")
        return
    arr = npy_writer(dst, shape, dtype)
    position = 0
    for chunk in pd.read_csv(src, header=None, chunksize=100000):
        budget.check()
        values = chunk.to_numpy(dtype=dtype)
        if inverse:
            # OGB adds reverse edges next to each original; bond features are duplicated.
            expanded = np.empty((len(values) * 2, values.shape[1]), dtype=dtype)
            expanded[0::2] = values
            expanded[1::2] = values[:, ::-1] if Path(src).name == "edge.csv.gz" else values
            values = expanded
        arr[position:position + len(values)] = values
        position += len(values)
    if position != shape[0]:
        raise ValueError(f"Unexpected number of CSV rows in {src}: {position} != {shape[0]}")
    arr.flush()
    json_write(marker, {"shape": list(shape), "dtype": str(np.dtype(dtype))})


def prepare(dataset, cache_root, download_root, seconds=26000):
    require_restore("prepare: before cache-existence check")
    if dataset not in DATASETS:
        raise ValueError(dataset)
    budget = Budget(seconds)
    target = Path(cache_root) / dataset
    marker = target / "manifest.json"
    if marker.exists():
        cache = Cache(cache_root, dataset)
        cache.validate()
        print(f"Verified complete cache: {target}", flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    from rdkit import rdBase
    if tuple(map(int, rdBase.rdkitVersion.split(".")[:3])) != (2024, 3, 5):
        raise RuntimeError("RDKit 2024.3.5 is required for legacy SMILES. Install, restart kernel, Run All.")
    raw_parent, inverse = official_raw(dataset, download_root, budget)
    raw = raw_parent / "raw"
    spec = DATASETS[dataset]
    counts = pd.read_csv(raw / "num-node-list.csv.gz", header=None).to_numpy(np.int64).ravel()
    edges = pd.read_csv(raw / "num-edge-list.csv.gz", header=None).to_numpy(np.int64).ravel()
    if len(counts) != spec["n"] or len(edges) != spec["n"] or (counts < 1).any():
        raise ValueError("Unexpected graph counts; refusing to change official rows")
    stored_edges = edges * (2 if inverse else 1)
    node_ptr = np.concatenate(([0], np.cumsum(counts)))
    edge_ptr = np.concatenate(([0], np.cumsum(stored_edges)))
    np.save(target / "node_ptr.npy", node_ptr)
    np.save(target / "edge_ptr.npy", edge_ptr)
    splits = {k: pd.read_csv(raw_parent / f"split/scaffold/{k}.csv.gz", header=None)
              .to_numpy(np.int64).ravel() for k in ("train", "valid", "test")}
    assert_split_integrity(splits, spec["n"])
    for k, idx in splits.items():
        np.save(target / f"{k}_idx.npy", idx)
    copy_csv_to_npy(raw / "node-feat.csv.gz", target / "nodes.npy", (int(node_ptr[-1]), 9), np.int16, budget)
    copy_csv_to_npy(raw / "edge.csv.gz", target / "edges.npy", (int(edge_ptr[-1]), 2), np.int32, budget, inverse)
    copy_csv_to_npy(raw / "edge-feat.csv.gz", target / "bonds.npy", (int(edge_ptr[-1]), 3), np.int8, budget, inverse)
    copy_csv_to_npy(raw / "graph-label.csv.gz", target / "labels.npy",
                    (spec["n"], spec["tasks"]), np.float32, budget)
    labels = np.load(target / "labels.npy", mmap_mode="r")
    finite = np.isfinite(labels)
    if not np.isin(labels[finite], [0, 1]).all() or (dataset == "ogbg-molhiv" and not finite.all()):
        raise ValueError("Unexpected labels; NaN is allowed only for missing assay measurements")
    mapping = pd.read_csv(raw_parent / "mapping/mol.csv.gz")
    if "smiles" not in mapping or len(mapping) != spec["n"] or mapping.smiles.isna().any():
        raise ValueError("SMILES mapping is not aligned with official graph rows")
    for id_col in ("mol_id", "graph_id"):
        if id_col in mapping:
            numeric_ids = pd.to_numeric(mapping[id_col], errors="coerce")
            if numeric_ids.notna().all() and not np.array_equal(numeric_ids, np.arange(spec["n"])):
                raise ValueError(f"{id_col} is not in official row order")
    smiles = mapping.smiles.tolist()
    prepare_fingerprints(target, smiles, budget)
    prepare_paths(target, counts, node_ptr, edge_ptr, budget)
    # Record prevalence only on training labels; validation/test labels are not used for weights.
    train_y = np.asarray(labels[splits["train"]])
    pos = np.nansum(train_y, axis=0)
    observed = np.isfinite(train_y).sum(0)
    if (observed == 0).any():
        raise ValueError("A task has no training labels")
    provenance = {
        "schema": SCHEMA, "dataset": dataset, "n": spec["n"], "tasks": spec["tasks"],
        "metric": spec["metric"], "split_type": "official_scaffold",
        "rdkit": rdBase.rdkitVersion, "fp_views": list(FP_VIEWS), "chirality": True,
        "fp_definition": "Morgan radius2 2048 bits + Morgan radius3 2048 bits + MACCS 167 bits",
        "path_limit": PATH_LIMIT, "inverse_edges_added": inverse,
        "sizes": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: file_digest(target / f"{k}_idx.npy") for k in splits},
        "mapping_sha256": file_digest(raw_parent / "mapping/mol.csv.gz"),
        "train_positive": pos.tolist(), "train_observed": observed.tolist(),
        "large_graphs_gt96": int((counts > 96).sum()), "large_graphs_gt128": int((counts > 128).sum()),
    }
    provenance["cache_sha256"] = digest(provenance)
    json_write(marker, provenance)
    Cache(cache_root, dataset).validate()
    print(f"Prepared {dataset}: all {spec['n']:,} molecules; no rows dropped.", flush=True)


def prepare_fingerprints(target, smiles, budget):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    generators = [rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=2048, includeChirality=True)
                  for r in (2, 3)]
    fp = npy_writer(target / "fp.npy", (len(smiles), FP_DIM), np.uint8)
    marker = target / "fp_progress.json"
    start = json_read(marker)["next_row"] if marker.exists() else 0
    for i in range(start, len(smiles)):
        if i % 500 == 0:
            fp.flush()
            json_write(marker, {"next_row": i})
            budget.check()
            if i % 25000 == 0:
                print(f"Fingerprints {i:,}/{len(smiles):,}", flush=True)
        mol = Chem.MolFromSmiles(smiles[i])
        if mol is None:
            json_write(target / "parse_failure.json", {"index": i, "smiles": smiles[i]})
            raise ValueError(f"SMILES row {i} cannot be parsed. No row was dropped/zero-filled. Check RDKit.")
        fp[i, :2048] = generators[0].GetFingerprintAsNumPy(mol)
        fp[i, 2048:4096] = generators[1].GetFingerprintAsNumPy(mol)
        fp[i, 4096:] = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    fp.flush()
    json_write(marker, {"next_row": len(smiles)})


def prepare_paths(target, counts, node_ptr, edge_ptr, budget):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    sizes = np.where(counts <= PATH_LIMIT, counts * counts, 0)
    ptr = np.concatenate(([0], np.cumsum(sizes)))
    np.save(target / "path_ptr.npy", ptr)
    values = npy_writer(target / "paths.npy", (int(ptr[-1]),), np.uint8)
    edges = np.load(target / "edges.npy", mmap_mode="r")
    marker = target / "path_progress.json"
    start = json_read(marker)["next_row"] if marker.exists() else 0
    for i in range(start, len(counts)):
        if i % 500 == 0:
            values.flush()
            json_write(marker, {"next_row": i})
            budget.check()
        n = int(counts[i])
        if ptr[i + 1] == ptr[i]:
            continue  # Large graphs use the declared all-node sparse/latent branch, not truncation.
        e = edges[edge_ptr[i]:edge_ptr[i + 1]]
        adj = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        distance = shortest_path(adj, directed=False, unweighted=True)
        values[ptr[i]:ptr[i + 1]] = np.minimum(distance, 9).astype(np.uint8).ravel()
    values.flush()
    json_write(marker, {"next_row": len(counts)})


class Cache:
    def __init__(self, root, dataset):
        require_restore("Cache.__init__")
        self.path = Path(root) / dataset
        self.meta = json_read(self.path / "manifest.json")
        self.dataset = dataset
        if self.meta["schema"] != SCHEMA or self.meta["dataset"] != dataset:
            raise ValueError("Incompatible cache")
        self.splits = {k: np.load(self.path / f"{k}_idx.npy") for k in ("train", "valid", "test")}
        for name in ("nodes", "edges", "bonds", "labels", "fp", "paths", "node_ptr", "edge_ptr", "path_ptr"):
            setattr(self, name, np.load(self.path / f"{name}.npy", mmap_mode="r"))
        self.counts = np.diff(self.node_ptr)

    def validate(self):
        assert_split_integrity(self.splits, self.meta["n"])
        for name, expected in self.meta["split_sha256"].items():
            if file_digest(self.path / f"{name}_idx.npy") != expected:
                raise ValueError("Cached official split changed")
        if self.labels.shape != (self.meta["n"], self.meta["tasks"]) or self.fp.shape != (self.meta["n"], FP_DIM):
            raise ValueError("Cache shape mismatch")
        if len(self.nodes) != self.node_ptr[-1] or len(self.edges) != self.edge_ptr[-1]:
            raise ValueError("Incomplete graph cache")
        for col, size in enumerate(ATOM_DIMS):
            if self.nodes[:, col].min() < 0 or self.nodes[:, col].max() >= size:
                raise ValueError(f"Invalid atom feature column {col}")
        for col, size in enumerate(BOND_DIMS):
            if self.bonds[:, col].min() < 0 or self.bonds[:, col].max() >= size:
                raise ValueError(f"Invalid bond feature column {col}")

    def graph(self, i):
        a, b = int(self.node_ptr[i]), int(self.node_ptr[i + 1])
        c, d = int(self.edge_ptr[i]), int(self.edge_ptr[i + 1])
        lo, hi = int(self.path_ptr[i]), int(self.path_ptr[i + 1])
        edges = np.asarray(self.edges[c:d])
        if edges.size and (edges.min() < 0 or edges.max() >= b - a):
            raise ValueError("Graph edge indices are out of range")
        return {"x": np.asarray(self.nodes[a:b]), "edge": edges,
                "bond": np.asarray(self.bonds[c:d]), "id": int(i),
                "path": (np.asarray(self.paths[lo:hi]).reshape(b - a, b - a) if hi > lo else None)}


def graph_batches(cache, indices, seed, epoch, max_graphs=128, max_nodes=4096, pair_cells=150000):
    """Random windowed size bucketing. Each official row occurs once per epoch."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
    idx = np.asarray(indices).copy()
    rng.shuffle(idx)
    batches = []
    for offset in range(0, len(idx), 2048):
        window = idx[offset:offset + 2048]
        window = window[np.argsort(cache.counts[window], kind="stable")]
        current, nodes, largest = [], 0, 0
        for i in window:
            n = int(cache.counts[i])
            projected = max(largest, min(n, PATH_LIMIT))
            if current and (len(current) >= max_graphs or nodes + n > max_nodes
                            or (len(current) + 1) * projected * projected > pair_cells):
                batches.append(np.asarray(current, dtype=np.int64))
                current, nodes, largest = [], 0, 0
            current.append(i)
            nodes += n
            largest = max(largest, min(n, PATH_LIMIT))
        if current:
            batches.append(np.asarray(current, dtype=np.int64))
    rng.shuffle(batches)
    return batches


def collate(cache, indices, need_reverse=True):
    import torch
    graphs = [cache.graph(int(i)) for i in indices]
    counts = np.asarray([len(g["x"]) for g in graphs], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    x = np.concatenate([g["x"] for g in graphs])
    edge = np.concatenate([g["edge"] + offsets[k] for k, g in enumerate(graphs)], axis=0)
    bond = np.concatenate([g["bond"] for g in graphs])
    # Review speed-up: only the directed-bond model (g03) reads "reverse"; skip the Python mapping otherwise.
    reverse = np.empty(len(edge) if need_reverse else 0, dtype=np.int64)
    e_offset = 0
    for g in (graphs if need_reverse else ()):
        mapping = {(int(a), int(b)): j for j, (a, b) in enumerate(g["edge"])}
        for j, (a, b) in enumerate(g["edge"]):
            if (int(b), int(a)) not in mapping:
                raise ValueError("Directed-bond model requires reverse molecular edges")
            reverse[e_offset + j] = mapping[(int(b), int(a))] + e_offset
        e_offset += len(g["edge"])
    batch = np.repeat(np.arange(len(graphs)), counts)
    pos = np.concatenate([np.arange(n) for n in counts])
    return {"x": torch.as_tensor(x.copy(), dtype=torch.long),
            "edge": torch.as_tensor(edge.T.copy(), dtype=torch.long),
            "bond": torch.as_tensor(bond.copy(), dtype=torch.long),
            "reverse": torch.as_tensor(reverse), "batch": torch.as_tensor(batch),
            "pos": torch.as_tensor(pos), "counts": torch.as_tensor(counts),
            "paths": [g["path"] for g in graphs], "n_graphs": len(graphs),
            "ids": np.asarray(indices, dtype=np.int64)}


def to_device(batch, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
