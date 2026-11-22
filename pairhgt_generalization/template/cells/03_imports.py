# --- Imports and environment checks ---
import sys, json, copy, shutil, random, math, subprocess, statistics, platform, hashlib

def _missing(mods):
    out = []
    for m in mods:
        try:
            __import__(m)
        except ImportError:
            out.append(m)
    return out

if IS_KAGGLE:
    for _mod, _pip in [("ogb", "ogb"), ("torch_geometric", "torch_geometric"), ("rdkit", "rdkit")]:
        if _missing([_mod]):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pip])
else:
    _need = _missing(["ogb", "torch_geometric", "sklearn", "scipy", "pandas", "tqdm", "matplotlib"])
    if _need:
        raise ImportError(f"Missing in this environment: {_need}. Ask before installing anything into the training environment.")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from tqdm.auto import tqdm
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error

try:  # newer torch refuses to unpickle PyG classes by default; allow the ones the processed files need
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage
    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
except Exception:
    pass

import torch_geometric
import ogb
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
from torch_geometric.data import InMemoryDataset
from torch_geometric.datasets import LRGBDataset
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch
from torch_geometric.loader import DataLoader as PyGDataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | PyG {torch_geometric.__version__} | OGB {ogb.__version__}")

if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True     # as in the molpcba notebook and the official main.py
    torch.backends.cudnn.allow_tf32 = True
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    if GPU_MEM_FRACTION:
        torch.cuda.set_per_process_memory_fraction(float(GPU_MEM_FRACTION))
    print(f"GPU: {torch.cuda.get_device_name(0)} | capability {arch} | {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB")
    try:   # a real kernel launch: catches "no kernel image" on a PyTorch build that does not know this GPU
        _a = torch.randn(64, 64, device=DEVICE)
        float((_a @ _a).sum())
    except Exception as e:
        raise RuntimeError(f"This PyTorch build cannot run kernels on {arch}: {e}")
    if arch not in torch.cuda.get_arch_list():
        print(f"WARNING: {arch} is not in this build's arch list {torch.cuda.get_arch_list()}; running through PTX JIT may be slow.")
elif REQUIRE_CUDA:
    raise RuntimeError("CUDA is not available. Check the driver and install a CUDA build of PyTorch "
                       "(set REQUIRE_CUDA = False only for a CPU smoke test).")
else:
    print("WARNING: running on CPU")

ENV_INFO = dict(gpu=(torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu"), torch=torch.__version__, cuda_build=torch.version.cuda,
                pyg=torch_geometric.__version__, ogb=ogb.__version__, python=platform.python_version(), platform=platform.platform(),
                is_kaggle=bool(IS_KAGGLE), num_workers=NUM_WORKERS)
