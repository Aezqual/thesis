"""Synthetic checks only. None of the generated values are OGB experimental results."""
from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import numpy as np

from .common import assert_split_integrity, local_metrics, validate_predictions


def cpu_reference_checks():
    y = np.array([[0, np.nan], [1, 1], [0, 0], [1, np.nan]], dtype=float)
    p = np.array([[.1, .8], [.9, .9], [.2, .1], [.8, .7]])
    metrics = local_metrics(y, p)
    assert metrics["ap"] == metrics["rocauc"] == 1
    changed = p.copy()
    changed[~np.isfinite(y)] = 0.02
    assert local_metrics(y, changed)["ap"] == 1
    assert np.isclose(local_metrics(y[:, :1], np.full((4, 1), .5))["rocauc"], .5)
    assert_split_integrity({"train": np.array([0, 2]), "valid": np.array([1]), "test": np.array([3])}, 4)
    try:
        assert_split_integrity({"train": np.array([0, 2]), "valid": np.array([2]), "test": np.array([3])}, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping split was not rejected")
    try:
        validate_predictions(y, np.full_like(p, np.nan))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN predictions were accepted")
    return {"masking": "passed", "metric_reference": "passed", "split_integrity": "passed"}


def synthetic_graph(n, seed=1):
    from .data import ATOM_DIMS, BOND_DIMS
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.integers(0, dim, n) for dim in ATOM_DIMS])
    # A path: both directions, no edge for an isolated one-atom graph.
    edges = np.array([(a, b) for i in range(n - 1) for a, b in [(i, i + 1), (i + 1, i)]], dtype=np.int64).reshape(-1, 2)
    bond = np.column_stack([rng.integers(0, dim, len(edges)) for dim in BOND_DIMS])
    paths = np.minimum(np.abs(np.arange(n)[:, None] - np.arange(n)[None]), 9).astype(np.uint8)
    return {"x": x, "edge": edges, "bond": bond, "path": paths if n <= 128 else None}


class ToyCache:
    def __init__(self, graphs):
        self.graphs = graphs

    def graph(self, i):
        return dict(self.graphs[i], id=i)


def neural_checks(model_names=None):
    import torch
    from .data import collate, FP_DIM
    from .models import GNN_MODELS, NN_MODELS, candidate_configs, make_model, masked_loss
    torch.set_num_threads(2)
    torch.manual_seed(28)
    names = list(model_names or (*NN_MODELS, *GNN_MODELS))
    results = {}
    for name in names:
        if name not in (*GNN_MODELS, *NN_MODELS):
            continue
        config = candidate_configs(name, "ogbg-molhiv")[0]
        config.update(hidden=16, layers=1, dropout=0, amp=False, cycles=2)
        model = make_model(config, 3)
        if name in GNN_MODELS:
            graphs = [synthetic_graph(4), synthetic_graph(1, 2), synthetic_graph(6, 3)]
            cache = ToyCache(graphs)
            data = collate(cache, np.arange(3))
        else:
            data = torch.rand(3, FP_DIM)
        prediction = model(data)
        assert prediction.shape == (3, 3), (name, prediction.shape)
        target = torch.tensor([[1., 0., float("nan")], [0., 1., 0.], [1., float("nan"), 1.]])
        loss = masked_loss(prediction, target)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), name
        model.eval()
        if name in GNN_MODELS:
            with torch.no_grad():
                original = model(data)
                permuted = []
                for graph in graphs:
                    g = copy.deepcopy(graph)
                    permutation = np.arange(len(g["x"]))[::-1].copy()
                    inverse = np.argsort(permutation)
                    g["x"] = g["x"][permutation]
                    g["edge"] = inverse[g["edge"]]
                    if g["path"] is not None:
                        g["path"] = g["path"][np.ix_(permutation, permutation)]
                    permuted.append(g)
                reordered = model(collate(ToyCache(permuted), np.arange(3)))
                assert torch.allclose(original, reordered, atol=2e-5, rtol=2e-4), f"{name}: permutation invariance"
                for i in range(3):
                    alone = model(collate(cache, np.asarray([i])))
                    assert torch.allclose(original[i], alone[0], atol=2e-5, rtol=2e-4), f"{name}: padding/cross-graph leakage"
                if name in ("g07_bond_path_former", "g09_triad_refiner", "g10_recycle_triad"):
                    large = model(collate(ToyCache([synthetic_graph(130)]), np.array([0])))
                    assert torch.isfinite(large).all(), f"{name}: all-node large graph branch"
        results[name] = "forward/backward passed; graph models also checked for permutation/padding invariance"
    logits = torch.tensor([[2., 3.]], requires_grad=True)
    y = torch.tensor([[1., float("nan")]])
    masked_loss(logits, y).backward()
    assert logits.grad[0, 1] == 0, "Missing labels leaked into gradients"
    empty = torch.tensor([[float("nan"), float("nan")]])
    assert masked_loss(logits, empty).item() == 0
    return results


def run(selected=None, require_torch=False):
    report = {"synthetic_only": True, "cpu_reference": cpu_reference_checks()}
    try:
        import torch
    except ImportError:
        if require_torch:
            raise RuntimeError("PyTorch is required; enable a Kaggle GPU session with PyTorch installed")
        report["neural_checks"] = "NOT RUN: PyTorch unavailable"
    else:
        report["neural_checks"] = neural_checks(selected)
        report["torch_version"] = torch.__version__
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

