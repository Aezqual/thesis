"""Sanity check: library versions, CUDA, and loading ogbg-molhiv."""
import ogb_compat  # noqa: F401  (must come before loading OGB datasets)
import torch
import torch_geometric
import ogb
import rdkit
from ogb.graphproppred import PygGraphPropPredDataset

print(f"torch:           {torch.__version__}")
print(f"torch_geometric: {torch_geometric.__version__}")
print(f"ogb:             {ogb.__version__}")
print(f"rdkit:           {rdkit.__version__}")

cuda = torch.cuda.is_available()
print(f"CUDA available:  {cuda}")
if cuda:
    print(f"GPU:             {torch.cuda.get_device_name(0)}")

dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root="data")
print(dataset)
print(dataset[0])

split = dataset.get_idx_split()
print(f"train/valid/test: {len(split['train'])} / {len(split['valid'])} / {len(split['test'])}")
