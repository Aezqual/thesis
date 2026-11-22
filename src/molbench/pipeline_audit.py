"""Check packed caches against OGB's official CSV graph loader and raw labels.

No prediction or model selection uses test labels here. This is an equality check
of data representations, including the official split metadata.
"""
from __future__ import annotations
import inspect
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .common import Budget, json_read, json_write, file_digest
from .data import Cache, official_raw
from .session_restore import require_restore


def same_graph(packed, official, index):
    checks = ((packed["x"], official["node_feat"], "atom features"),
              (packed["edge"].T, official["edge_index"], "edge indices"),
              (packed["bond"], official["edge_feat"], "bond features"))
    if len(packed["x"]) != int(official["num_nodes"]):
        raise ValueError(f"Official graph size mismatch at molecule {index}")
    for a, b, name in checks:
        if not np.array_equal(a, b):
            raise ValueError(f"Official {name} mismatch at molecule {index}")


def audit(dataset, cache_root, download_root, seconds):
    require_restore("official pipeline audit")
    import ogb
    from ogb.io.read_graph_raw import read_csv_graph_raw
    budget = Budget(seconds)
    cache = Cache(cache_root, dataset)
    target = Path(cache_root) / dataset / "official_audit.json"
    hashes = {p.name: file_digest(p) for p in sorted(cache.path.glob("*.npy"))}
    key = dict(cache_sha256=cache.meta["cache_sha256"], array_sha256=hashes,
               ogb_version=ogb.__version__,
               loader_sha256=hashlib.sha256(inspect.getsource(read_csv_graph_raw).encode()).hexdigest())
    if target.exists() and json_read(target).get("identity") == key:
        print(f"Official cache audit already passed; array hashes verified: {dataset}", flush=True)
        return json_read(target)
    raw_parent, inverse = official_raw(dataset, download_root, budget)
    labels = pd.read_csv(raw_parent / "raw/graph-label.csv.gz", header=None).to_numpy(dtype=np.float32)
    if not np.array_equal(labels, cache.labels, equal_nan=True):
        raise ValueError("Official labels/NaN mask differ from the cache")
    for split in ("train", "valid", "test"):
        ids = pd.read_csv(raw_parent / "split/scaffold" / f"{split}.csv.gz", header=None).to_numpy(np.int64).ravel()
        if not np.array_equal(ids, cache.splits[split]):
            raise ValueError(f"Official scaffold IDs/order differ for {split}")
    del labels
    budget.check(180)
    # This is OGB's own implementation, independent of this suite's CSV converter.
    graphs = read_csv_graph_raw(str(raw_parent / "raw"), add_inverse_edge=inverse)
    if len(graphs) != cache.meta["n"]:
        raise ValueError("Official graph count differs")
    for i, graph in enumerate(graphs):
        if i % 512 == 0:
            budget.check(60)
        same_graph(cache.graph(i), graph, i)
    result = dict(identity=key, status="passed", graphs_checked=len(graphs),
                  labels_and_missing_mask="all equal", official_split_ids="all equal",
                  graph_loader="ogb.io.read_graph_raw.read_csv_graph_raw",
                  prediction_alignment="checked separately on every predict() call",
                  test_scores_computed=False)
    json_write(target, result)
    print(f"Official pipeline audit PASSED: {dataset}, every graph/label/split checked", flush=True)
    return result
