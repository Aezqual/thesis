"""Official OGB GIN+VN control, fetched once and frozen to an upstream commit.

Custom GNNs do not use this module. The official architecture is imported without
rewriting it. Its upstream CLI defaults and Adam LR are read from the same snapshot.
The suite adds resumability, finite checks and non-dropping deterministic batches;
this is a control under the suite trainer, not an exact published-run reproduction.
"""
from __future__ import annotations
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

from .common import file_digest, json_read, json_write

REFERENCE_MODEL = "ref_gin_virtual"
REPOSITORY = "snap-stanford/ogb"


def source_root():
    work = Path(os.environ.get("MOLBENCH_WORK_ROOT", "/kaggle/working"))
    return work / "molbench_downloads/ogbg-molpcba/ogb_reference"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "molbench-reference-control"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def prepare_reference(expected=None):
    root = source_root()
    receipt = root / "source.json"
    if receipt.exists():
        saved = json_read(receipt)
        if expected is not None and saved != expected:
            raise RuntimeError("The attached official reference source differs from this run's frozen snapshot")
        for name, checksum in saved["sha256"].items():
            if not (root / name).is_file() or file_digest(root / name) != checksum:
                raise RuntimeError(f"Incomplete/modified official reference source: {root / name}")
        return saved
    if expected is None:
        commit = json.loads(fetch(f"https://api.github.com/repos/{REPOSITORY}/commits/master"))["sha"]
    else:
        commit = expected["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected an immutable Git commit for the reference code")
    root.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name in ("gnn.py", "conv.py", "main_pyg.py", "LICENSE"):
        relative = name if name == "LICENSE" else f"examples/graphproppred/mol/{name}"
        payload = fetch(f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{relative}")
        if name.endswith(".py"):
            compile(payload, name, "exec")
        tmp = root / (name + ".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, root / name)
        checksums[name] = file_digest(root / name)
    saved = {"repository": REPOSITORY, "commit": commit, "sha256": checksums}
    if expected is not None and saved != expected:
        raise RuntimeError("Downloaded reference bytes do not match the saved snapshot")
    json_write(receipt, saved)
    print(f"Official GIN+VN source frozen: {REPOSITORY}@{commit}", flush=True)
    return saved


def parse_reference_defaults(source):
    """Fail if upstream changes; do not invent undocumented reference defaults."""
    tree = ast.parse(source)
    defaults, adam_lrs = {}, []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    for kw in node.keywords:
                        if kw.arg == "default":
                            try:
                                defaults[arg.value[2:]] = ast.literal_eval(kw.value)
                            except (ValueError, TypeError):
                                pass
        if node.func.attr == "Adam":
            for kw in node.keywords:
                if kw.arg == "lr":
                    adam_lrs.append(float(ast.literal_eval(kw.value)))
    required = {"num_layer", "emb_dim", "drop_ratio", "batch_size", "epochs"}
    if not required <= defaults.keys() or len(set(adam_lrs)) != 1:
        raise RuntimeError("Upstream CLI defaults changed; inspect frozen main_pyg.py before running the control")
    return defaults, adam_lrs[0]


def reference_config(dataset):
    if dataset != "ogbg-molpcba":
        raise ValueError("The extra reference control is PCBA only")
    provenance = prepare_reference()
    defaults, lr = parse_reference_defaults((source_root() / "main_pyg.py").read_text())
    epochs = int(defaults["epochs"])
    return dict(model=REFERENCE_MODEL, config_revision="official_gin_control_v7",
                hidden=int(defaults["emb_dim"]), layers=int(defaults["num_layer"]),
                dropout=float(defaults["drop_ratio"]), batch_size=int(defaults["batch_size"]),
                optimizer="Adam", lr=lr, weight_decay=0., max_epochs=epochs,
                min_epochs=epochs, patience=max(1, (epochs+2)//3), cosine_t_max=epochs-1,
                eta_min=lr, warmup_epochs=0, max_nodes=1000000000, pair_cells=1000000000,
                amp=False, fp32_retry=True, max_nonfinite_batches=100, grad_clip=None,
                pos_weight="none", rank_weight=0., ablation="none", initialize_prior=False,
                virtual_node=True, pooling="mean", normalization="batch", residual=False,
                reference_source=provenance, candidate="official_GIN_VN_control",
                training_departures=["deterministic batches", "retain final singleton via rebatching",
                                     "resumable checkpoints", "finite-step guards", "validation-only selection"])


def OfficialGINVirtual(config, tasks):
    import torch
    from torch_geometric.data import Data
    prepare_reference(config["reference_source"])
    root = source_root()
    # OGB's gnn.py imports its adjacent conv.py as 'conv'. Keep that import scoped.
    original = sys.modules.get("conv")
    try:
        spec = importlib.util.spec_from_file_location("conv", root / "conv.py")
        conv = importlib.util.module_from_spec(spec)
        sys.modules["conv"] = conv
        spec.loader.exec_module(conv)
        spec = importlib.util.spec_from_file_location("molbench_ogb_reference_gnn", root / "gnn.py")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
    finally:
        if original is None:
            sys.modules.pop("conv", None)
        else:
            sys.modules["conv"] = original

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.official = upstream.GNN(num_tasks=tasks, num_layer=config["layers"],
                emb_dim=config["hidden"], gnn_type="gin", virtual_node=True,
                residual=False, drop_ratio=config["dropout"], JK="last", graph_pooling="mean")

        @property
        def head(self):
            # Expose the existing official layer without registering it twice.
            return (self.official.graph_pred_linear,)

        def forward(self, batch):
            data = Data(x=batch["x"], edge_index=batch["edge"], edge_attr=batch["bond"],
                        batch=batch["batch"])
            return self.official(data)

    return Wrapper()
