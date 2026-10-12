"""Make OGB's PyG datasets loadable under torch>=2.6 (torch.load weights_only=True default).

OGB 1.3.6 saves PyG Data objects with torch.save and reloads them with a bare
torch.load, which now rejects non-tensor globals. Importing this module allowlists
the PyG classes those files contain. Import it before constructing any OGB dataset.
"""
import torch
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
