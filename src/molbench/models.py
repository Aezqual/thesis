"""Six reference models are elsewhere/FP-only; these ten GNNs are research candidates.

The pair/triangle/recycling models borrow general ideas, not AlphaFold's protein
architecture, pretrained weights, MSA pipeline, structure module or accuracy claims.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import ATOM_DIMS, BOND_DIMS, FP_DIM, FP_VIEWS

ML_MODELS = ("ml_logistic", "ml_random_forest", "ml_xgboost")
NN_MODELS = ("nn_mlp", "nn_residual", "nn_view_transformer")
GNN_MODELS = (
    "g01_bondgate_jk", "g02_moment_router", "g03_atom_bond_dual", "g04_diffusion_mix",
    "g05_ring_context", "g06_latent_relay", "g07_bond_path_former", "g08_assay_queries",
    "g09_triad_refiner", "g10_recycle_triad",
)
MODEL_NOTES = {
    "g01_bondgate_jk": ("BondGate-JK", "Bond-gated local messages, virtual context and learned depth pooling.",
                       "Test whether bond-dependent gates plus shallow/deep mixtures generalize across scaffolds."),
    "g02_moment_router": ("MomentRouter", "A learned mixture of neighbor sum, mean, maximum and standard deviation.",
                         "Test whether different local statistics help distinguish atom environments."),
    "g03_atom_bond_dual": ("AtomBond-Dual", "Coupled atom and directed-bond states; immediate reverse messages excluded.",
                          "Test whether atom-to-bond feedback adds value beyond directed-bond propagation."),
    "g04_diffusion_mix": ("DiffusionMix", "Adaptive one/two/three-hop diffusion with a persistent input anchor.",
                         "Test whether each atom benefits from learning its own effective neighborhood range."),
    "g05_ring_context": ("RingContext", "Bond-aware local backbone exchanging messages with ring/acyclic group tokens.",
                        "Test a chemically motivated two-group context; these are not individual ring identities."),
    "g06_latent_relay": ("LatentRelay", "Local bond messages plus a small learned set of global relay tokens.",
                        "Test global communication without quadratic all-atom attention."),
    "g07_bond_path_former": ("BondPathFormer", "Local/latent backbone plus bond- and shortest-path-biased atom attention.",
                            "Test explicit molecular pair structure against the latent-only global model."),
    "g08_assay_queries": ("AssayQuery-GNN", "Shared bond/latent encoder and learned task-specific atom attention.",
                         "Test task-specific readout on 128 PCBA assays; HIV has a single query."),
    "g09_triad_refiner": ("TriadRefiner", "Atom-pair states, gated triangle multiplicative updates and pair-biased attention.",
                         "Test whether three-atom relational consistency improves property prediction."),
    "g10_recycle_triad": ("RecycleTriad", "Weight-shared iterative atom/pair refinement with gated recycling.",
                          "Test whether repeated refinement improves upon a single pass at matched width."),
}


def scatter_sum(x, index, n):
    # Float32 aggregation reduces half-precision overflow and preserves gradients.
    return x.float().new_zeros((n,) + x.shape[1:]).index_add(0, index, x.float())


def scatter_mean(x, index, n):
    count = torch.bincount(index, minlength=n).clamp_min(1).float()
    return scatter_sum(x, index, n) / count.reshape((-1,) + (1,) * (x.ndim - 1))


def scatter_max(x, index, n):
    out = x.float().new_full((n,) + x.shape[1:], -1e30)
    expanded = index.reshape((-1,) + (1,) * (x.ndim - 1)).expand_as(x)
    out = out.scatter_reduce(0, expanded, x.float(), reduce="amax", include_self=True)
    return torch.where(out < -1e29, torch.zeros_like(out), out)


def segment_softmax(score, index, n):
    score = score.float()
    maximum = scatter_max(score, index, n)
    e = torch.exp(score - maximum[index])
    return e / scatter_sum(e, index, n)[index].clamp_min(1e-12)


class CategoricalEncoder(nn.Module):
    def __init__(self, dims, hidden):
        super().__init__()
        self.fields = nn.ModuleList([nn.Embedding(n, hidden) for n in dims])
        for emb in self.fields:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, x):
        return sum(layer(x[:, i]) for i, layer in enumerate(self.fields))


def mlp(din, hidden, dout, dropout=0.0):
    return nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dout))


class SafeBatchNorm1d(nn.BatchNorm1d):
    """Do not discard an isolated atom/edge just to satisfy BatchNorm's batch size."""
    def forward(self, x):
        if x.shape[0] == 0:
            return x
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                training=False, momentum=self.momentum, eps=self.eps)
        return super().forward(x)


def normalization(d, kind="layer"):
    if kind == "batch":
        return SafeBatchNorm1d(d)
    if kind == "layer":
        return nn.LayerNorm(d)
    raise ValueError(kind)


class Pool(nn.Module):
    def __init__(self, d, mode="mixed"):
        super().__init__()
        self.mode = mode
        if mode == "mixed":
            self.gate = nn.Linear(d, 1)
            self.project = nn.Linear(d * 3, d)
        elif mode != "mean":
            raise ValueError(mode)

    def forward(self, h, batch, n):
        if self.mode == "mean":
            return scatter_mean(h, batch, n)
        attention = segment_softmax(self.gate(h), batch, n)
        return self.project(torch.cat([scatter_mean(h, batch, n), scatter_max(h, batch, n),
                                       scatter_sum(attention * h, batch, n)], -1))


class BondBlock(nn.Module):
    def __init__(self, d, dropout, mode="gate", norm="layer"):
        super().__init__()
        self.mode, self.dropout = mode, dropout
        self.norm = normalization(d, norm)
        self.message = mlp(2 * d, d, d)
        self.gate = nn.Linear(3 * d, d)
        self.update = mlp(2 * d, 2 * d, d, dropout)
        self.router = nn.Linear(d, 4) if mode == "moments" else None
        self.epsilon = nn.Parameter(torch.zeros(()))

    def forward(self, h, edge, e):
        src, dst = edge
        x = self.norm(h)
        message = self.message(torch.cat([x[src], e], -1))
        message = message * torch.sigmoid(self.gate(torch.cat([x[src], x[dst], e], -1)))
        total = scatter_sum(message, dst, len(h))
        if self.mode == "moments":
            mean = scatter_mean(message, dst, len(h))
            variance = (scatter_mean(message.float().square(), dst, len(h)) - mean.square()).clamp_min(0)
            std = torch.sqrt(variance + 1e-6)
            stats = torch.stack([total, mean, scatter_max(message, dst, len(h)), std], 1)
            aggregate = (self.router(x).softmax(-1).unsqueeze(-1) * stats).sum(1)
        else:
            aggregate = total
        update = self.update(torch.cat([(1 + self.epsilon) * x, aggregate], -1))
        return h + F.dropout(update, self.dropout, training=self.training)


class DiffusionBlock(nn.Module):
    def __init__(self, d, dropout, norm="layer", bond_values=False):
        super().__init__()
        self.edge_gate = nn.Linear(d, d)
        self.router = nn.Linear(d, 3)
        self.norm = normalization(d, norm)
        self.update = mlp(2 * d, 2 * d, d, dropout)
        self.anchor = nn.Parameter(torch.tensor(-2.0))
        # Review fix (diffusion_bond_values): the gates are normalized per destination atom, so bond
        # features cancel completely for an atom with one neighbour and never enter message values.
        # A learned bond term in the messages lets bond types reach every atom.
        self.edge_value = nn.Linear(d, d, bias=False) if bond_values else None

    def forward(self, h, h0, edge, e):
        src, dst = edge
        x = self.norm(h)
        weights = torch.sigmoid(self.edge_gate(e)).float()
        values = self.edge_value(e).float() if self.edge_value is not None else None
        denom = scatter_sum(weights, dst, len(h)).clamp_min(1e-6)
        hops, current = [], x
        for _ in range(3):
            message = current[src] if values is None else current[src] + values
            current = scatter_sum(message * weights, dst, len(h)) / denom
            hops.append(current)
        mixture = (torch.stack(hops, 1) * self.router(x).softmax(-1).unsqueeze(-1)).sum(1)
        return h + self.update(torch.cat([x, mixture], -1)) + self.anchor.sigmoid() * h0


def dense_nodes(h, b):
    n = b["n_graphs"]
    maximum = int(b["counts"].max().item())
    dense = h.new_zeros((n, maximum, h.shape[-1]))
    dense[b["batch"], b["pos"]] = h
    mask = torch.arange(maximum, device=h.device)[None] < b["counts"][:, None]
    return dense, mask


class Relay(nn.Module):
    def __init__(self, d, heads=4, tokens=8, dropout=0.1):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(tokens, d) * 0.02)
        self.read = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.write = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, h, b):
        dense, mask = dense_nodes(self.norm(h), b)
        query = self.tokens[None].expand(b["n_graphs"], -1, -1)
        tokens, _ = self.read(query, dense, dense, key_padding_mask=~mask, need_weights=False)
        tokens = tokens + query
        delta, _ = self.write(dense, tokens, tokens, need_weights=False)
        return self.gate.sigmoid() * delta[b["batch"], b["pos"]]


class RingContext(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.group_type = nn.Embedding(2, d)
        self.mix = nn.MultiheadAttention(d, 4, batch_first=True)
        self.project = mlp(2 * d, d, d)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, h, b):
        # OGB atom field 8 is is_in_ring. Group tokens are not identified ring systems.
        ring = b["x"][:, 8].clamp(0, 1)
        group = b["batch"] * 2 + ring
        tokens = scatter_mean(h, group, b["n_graphs"] * 2).reshape(b["n_graphs"], 2, -1)
        tokens = tokens + self.group_type.weight[None]
        tokens, _ = self.mix(tokens, tokens, tokens, need_weights=False)
        context = tokens[b["batch"], ring]
        return self.gate.sigmoid() * self.project(torch.cat([h, context], -1))


class AtomBondDual(nn.Module):
    def __init__(self, d, layers, dropout, norm="layer"):
        super().__init__()
        self.initial = nn.Linear(2 * d, d)
        self.bond_update = nn.ModuleList([mlp(3 * d, 2 * d, d, dropout) for _ in range(layers)])
        self.atom_update = nn.ModuleList([mlp(2 * d, 2 * d, d, dropout) for _ in range(layers)])
        self.norm_b = nn.ModuleList([normalization(d, norm) for _ in range(layers)])
        self.norm_a = nn.ModuleList([normalization(d, norm) for _ in range(layers)])

    def forward(self, h, e, b, feedback=True, virtual_ops=None):
        src, dst = b["edge"]
        s0 = F.gelu(self.initial(torch.cat([h[src], e], -1)))
        s = s0
        for bu, au, nb, na in zip(self.bond_update, self.atom_update, self.norm_b, self.norm_a):
            if virtual_ops is not None:
                h = virtual_ops[0](h)
            incoming = scatter_sum(s, dst, len(h))
            nonbacktracking = incoming[src] - s[b["reverse"]]
            atom_feedback = h[src] if feedback else torch.zeros_like(h[src])
            s = nb(s + bu(torch.cat([s0, nonbacktracking, atom_feedback], -1)))
            h = na(h + au(torch.cat([h, scatter_sum(s, dst, len(h))], -1)))
            if virtual_ops is not None:
                virtual_ops[1](h)
        return h


class PairBlock(nn.Module):
    def __init__(self, d, pair_dim=32, heads=4, triangles=False, exact=False, dropout=0.0):
        super().__init__()
        self.heads, self.triangles = heads, triangles
        self.dropout = dropout  # review switch (pair_dropout); 0 = original block
        self.qkv = nn.Linear(d, 3 * d)
        self.bias = nn.Linear(pair_dim, heads)
        self.out = nn.Linear(d, d)
        self.node_norm = nn.LayerNorm(d)
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.pair_ff = mlp(pair_dim, 2 * pair_dim, pair_dim, dropout)
        self.node_ff = mlp(d, 2 * d, d, dropout)
        self.left, self.right = nn.Linear(d, pair_dim), nn.Linear(d, pair_dim)
        if triangles or not exact:  # review fix (exact_params): no unused triangle weights in g07
            self.a, self.b = nn.Linear(pair_dim, pair_dim), nn.Linear(pair_dim, pair_dim)
            self.ga, self.gb = nn.Linear(pair_dim, pair_dim), nn.Linear(pair_dim, pair_dim)
            self.tri_out = nn.Linear(pair_dim, pair_dim)
            self.tri_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, pair, mask, enable_triangles=True):
        pair_mask = mask[:, :, None] & mask[:, None, :]
        u = self.node_norm(x)
        outer = self.left(u)[:, :, None] * self.right(u)[:, None, :]
        pair = pair + outer * pair_mask[..., None]
        z = self.pair_norm(pair)
        if self.triangles and enable_triangles:
            a = (self.a(z) * self.ga(z).sigmoid()) * pair_mask[..., None]
            c = (self.b(z) * self.gb(z).sigmoid()) * pair_mask[..., None]
            # t_ijc = sum_k a_ikc b_kjc / sqrt(number_of_real_atoms).
            # Triangle cost is cubic; this branch is restricted to <=96-atom graphs.
            tri = torch.einsum("bikc,bkjc->bijc", a.float(), c.float())
            tri = tri / mask.sum(1).float().sqrt()[:, None, None, None]
            pair = pair + self.tri_gate.sigmoid() * self.tri_out(tri)
        pair = (pair + self.pair_ff(self.pair_norm(pair))) * pair_mask[..., None]
        batch, nodes, width = x.shape
        q, k, v = self.qkv(u).reshape(batch, nodes, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        score = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(width // self.heads)
        score = score + self.bias(pair).permute(0, 3, 1, 2).float()
        score = score.masked_fill(~mask[:, None, None, :], -1e9)
        attention = F.dropout(score.softmax(-1), self.dropout, training=self.training)
        context = (attention @ v.float()).transpose(1, 2).reshape(batch, nodes, width)
        x = (x + self.out(context)) * mask[..., None]
        x = (x + self.node_ff(self.node_norm(x))) * mask[..., None]
        return x, pair


class PairRefiner(nn.Module):
    def __init__(self, d, triangles=False, recycling=False, limit=128, exact=False, dropout=0.0):
        super().__init__()
        self.limit, self.recycling = limit, recycling
        self.path = nn.Embedding(10, 32)
        self.bond = CategoricalEncoder(BOND_DIMS, 32)
        self.block = PairBlock(d, 32, triangles=triangles, exact=exact, dropout=dropout)
        if recycling or not exact:  # review fix (exact_params): no unused recycling weights in g07/g09
            self.recycle_norm = nn.LayerNorm(d)
            self.recycle_gate = nn.Parameter(torch.tensor(-1.0))
        self.output_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, h, batch, cycles=2, triangles=True, path_bias=True):
        selected = torch.nonzero(batch["counts"] <= self.limit).flatten()
        if not len(selected):
            return torch.zeros_like(h)
        mapping = torch.full((batch["n_graphs"],), -1, dtype=torch.long, device=h.device)
        mapping[selected] = torch.arange(len(selected), device=h.device)
        keep = mapping[batch["batch"]] >= 0
        local_b = mapping[batch["batch"][keep]]
        local_pos = batch["pos"][keep]
        max_n = int(batch["counts"][selected].max().item())
        x = h.new_zeros((len(selected), max_n, h.shape[-1]))
        x[local_b, local_pos] = h[keep]
        mask = torch.arange(max_n, device=h.device)[None] < batch["counts"][selected, None]
        # Review speed-up (same values): assemble all path matrices on the CPU and copy them to the
        # device once, instead of one host-to-device copy and one .item() sync per graph.
        counts_cpu = batch["counts"].detach().cpu().numpy()
        paths_np = np.full((len(selected), max_n, max_n), 9, dtype=np.int64)
        for j, original in enumerate(selected.detach().cpu().tolist()):
            n = int(counts_cpu[original])
            matrix = batch["paths"][original]
            if matrix is None:
                raise ValueError("Missing structural paths for a small graph")
            paths_np[j, :n, :n] = matrix
        paths = torch.as_tensor(paths_np, device=h.device)
        pair = self.path(paths) if path_bias else self.path(paths * 0) * 0
        src, dst = batch["edge"]
        edge_keep = keep[src]
        small_src, small_dst = src[edge_keep], dst[edge_keep]
        pair = pair.clone()
        pair[mapping[batch["batch"][small_src]], batch["pos"][small_src], batch["pos"][small_dst]] += self.bond(batch["bond"][edge_keep])
        initial = x
        n_cycles = cycles if self.recycling else 2
        for k in range(n_cycles):
            if self.recycling and k:
                x = initial + self.recycle_gate.sigmoid() * self.recycle_norm(x)
            x, pair = self.block(x, pair, mask, enable_triangles=triangles)
        delta = torch.zeros_like(h)
        delta[keep] = x[local_b, local_pos] - h[keep]
        return self.output_gate.sigmoid() * delta


class TaskReadout(nn.Module):
    def __init__(self, d, tasks):
        super().__init__()
        self.query = nn.Parameter(torch.randn(tasks, d) / math.sqrt(d))
        self.keys = nn.Linear(d, d)
        self.weights = nn.Parameter(torch.randn(tasks, d) / math.sqrt(d))
        self.bias = nn.Parameter(torch.zeros(tasks))

    def forward(self, h, b):
        # Attention is normalized separately for every graph AND every assay.
        scores = self.keys(h).float() @ self.query.float().T / math.sqrt(h.shape[-1])
        weights = segment_softmax(scores, b["batch"], b["n_graphs"])
        # Review speed/memory fix (same result): sum_i w_it (h_i . W_t) == (sum_i w_it h_i) . W_t,
        # which avoids the [atoms, tasks, hidden] intermediate of pooling first.
        values = h.float() @ self.weights.float().T
        return scatter_sum(weights * values, b["batch"], b["n_graphs"]) + self.bias


class GraphModel(nn.Module):
    def __init__(self, config, tasks):
        super().__init__()
        self.config, self.name = dict(config), config["model"]
        d, layers, dropout = config["hidden"], config["layers"], config["dropout"]
        self.atom = CategoricalEncoder(ATOM_DIMS, d)
        self.bond = CategoricalEncoder(BOND_DIMS, d)
        norm = config.get("normalization", "layer")
        self.input_norm = normalization(d, norm)
        mode = ("moments" if self.name == "g02_moment_router"
                and config.get("ablation") != "no_moment_router" else "gate")
        self.blocks = nn.ModuleList([BondBlock(d, dropout, mode, norm) for _ in range(layers)])
        self.pool = Pool(d, config.get("pooling", "mixed"))
        # Review switches; all default to the original V7.1 behaviour.
        exact = config.get("exact_params", False)
        task_readout = self.name == "g08_assay_queries" and config.get("ablation") != "shared_readout"
        if exact and task_readout:
            self.head = nn.Sequential(nn.Identity())  # the task readout replaces the head; nothing to train
        else:
            self.head = mlp(d, d, tasks, dropout)
        if not exact or self.name == "g01_bondgate_jk":
            self.jk = nn.Parameter(torch.zeros(layers + 1))
        self.virtual = mlp(d, d, d)
        self.virtual_gate = nn.Parameter(torch.tensor(-2.0))
        if config.get("virtual_node", False):
            self.virtual_embedding = nn.Parameter(torch.zeros(1, d))
            if config.get("virtual_per_depth", False):
                # Review fix: one normalization per depth (as in OGB's virtual node). A single shared
                # BatchNorm is normalized per depth in training but with one cross-depth average at
                # evaluation. No update follows the last layer, so layers - 1 norms suffice.
                self.virtual_norms = nn.ModuleList([normalization(d, norm) for _ in range(layers - 1)])
            else:
                self.virtual_norm = normalization(d, norm)
        self.output_norm = normalization(d, norm)
        self.dual = AtomBondDual(d, layers, dropout, norm) if self.name == "g03_atom_bond_dual" else None
        bond_values = config.get("diffusion_bond_values", False)
        self.diffusions = (nn.ModuleList([DiffusionBlock(d, dropout, norm, bond_values) for _ in range(layers)])
                           if self.name == "g04_diffusion_mix" else None)
        self.ring = RingContext(d) if self.name == "g05_ring_context" else None
        self.relay = (Relay(d, tokens=config.get("relay_tokens", 8), dropout=dropout)
                      if self.name in GNN_MODELS[5:] else None)
        self.pair = None
        if self.name in ("g07_bond_path_former", "g09_triad_refiner", "g10_recycle_triad"):
            tri = self.name != "g07_bond_path_former"
            # Review switch: dropout inside the pair block (attention, pair and node feed-forward),
            # which the global dropout never reached. 0 = original.
            self.pair = PairRefiner(d, triangles=tri, recycling=self.name == "g10_recycle_triad",
                                    limit=96 if tri else 128, exact=exact,
                                    dropout=config.get("pair_dropout", 0.0))
        self.task_readout = TaskReadout(d, tasks) if self.name == "g08_assay_queries" else None
        # Remove unused alternative stacks from the trainable parameter count.
        if self.dual is not None or self.diffusions is not None:
            self.blocks = nn.ModuleList([])

    def forward(self, b):
        ablation = self.config.get("ablation", "none")
        h = self.input_norm(self.atom(b["x"]))
        h0, e = h, self.bond(b["bond"])
        use_virtual = self.config.get("virtual_node", False) and ablation != "no_virtual"
        virtual_state = self.virtual_embedding.expand(b["n_graphs"], -1) if use_virtual else None

        def add_virtual(nodes):
            return nodes + virtual_state[b["batch"]]

        updates_done = 0

        def update_virtual(nodes):
            nonlocal virtual_state, updates_done
            depth, updates_done = updates_done, updates_done + 1
            if self.config.get("virtual_per_depth", False):
                if depth >= len(self.virtual_norms):
                    return  # after the last layer nothing reads the virtual state
                norm = self.virtual_norms[depth]
            else:
                norm = self.virtual_norm
            pooled = scatter_mean(nodes, b["batch"], b["n_graphs"])
            update = self.virtual(norm(pooled + virtual_state))
            virtual_state = virtual_state + self.virtual_gate.sigmoid() * F.dropout(
                update, self.config["dropout"], training=self.training)

        if self.dual is not None:
            h = self.dual(h, e, b, feedback=ablation != "no_atom_feedback",
                          virtual_ops=(add_virtual, update_virtual) if use_virtual else None)
        elif self.diffusions is not None:
            for layer in self.diffusions:
                if use_virtual:
                    h = add_virtual(h)
                h = layer(h, h0 if ablation != "no_anchor" else torch.zeros_like(h0), b["edge"], e)
                if use_virtual:
                    update_virtual(h)
        else:
            states = [h]
            for layer in self.blocks:
                if use_virtual:
                    h = add_virtual(h)
                h = layer(h, b["edge"], e)
                if use_virtual:
                    update_virtual(h)
                elif self.name == "g01_bondgate_jk" and "virtual_node" not in self.config and ablation != "no_virtual":
                    context = self.virtual(scatter_mean(h, b["batch"], b["n_graphs"]))
                    h = h + self.virtual_gate.sigmoid() * context[b["batch"]]
                if self.ring is not None and ablation != "no_ring_context":
                    h = h + self.ring(h, b)
                if self.relay is not None and ablation != "no_global":
                    h = h + self.relay(h, b)
                states.append(h)
            if self.name == "g01_bondgate_jk" and ablation != "no_jk":
                h = sum(w * state for w, state in zip(self.jk.softmax(0), states))
        if self.pair is not None and ablation != "no_pair":
            h = h + self.pair(h, b, cycles=1 if ablation == "no_recycling" else self.config.get("cycles", 3),
                              triangles=ablation != "no_triangles", path_bias=ablation != "no_paths")
        h = self.output_norm(h)
        if self.task_readout is not None and ablation != "shared_readout":
            return self.task_readout(h, b)
        return self.head(self.pool(h, b["batch"], b["n_graphs"]))


class FingerprintModel(nn.Module):
    def __init__(self, config, tasks):
        super().__init__()
        self.name = config["model"]
        d, drop = config["hidden"], config["dropout"]
        self.input = nn.Linear(FP_DIM, d)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d),
                                      nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
                                    for _ in range(config["layers"])])
        if self.name == "nn_view_transformer":
            self.views = nn.ModuleList([nn.Linear(size, d) for size in FP_VIEWS])
            self.view_types = nn.Parameter(torch.randn(3, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=drop, batch_first=True,
                                               activation="gelu", norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, config["layers"], enable_nested_tensor=False)
            self.input = nn.Identity()
            self.blocks = nn.ModuleList([])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, tasks))

    def forward(self, fp):
        x = fp.float()
        if self.name == "nn_view_transformer":
            pieces = torch.split(x, FP_VIEWS, dim=-1)
            h = torch.stack([layer(piece) for layer, piece in zip(self.views, pieces)], 1) + self.view_types[None]
            h = self.transformer(h).mean(1)
        else:
            h = F.gelu(self.input(x))
            for layer in self.blocks:
                update = layer(h)
                h = h + update if self.name == "nn_residual" else F.gelu(update)
        return self.head(h)


def make_model(config, tasks):
    if config["model"] == "ref_gin_virtual":
        from .reference import OfficialGINVirtual
        return OfficialGINVirtual(config, tasks)
    if config["model"] in GNN_MODELS:
        return GraphModel(config, tasks)
    if config["model"] in NN_MODELS:
        return FingerprintModel(config, tasks)
    raise ValueError(config["model"])


def masked_loss(logits, labels, pos_weight=None, rank_weight=0.0):
    mask = torch.isfinite(labels)
    if not mask.any():
        return logits.sum() * 0
    target = torch.nan_to_num(labels, nan=0.0)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(),
                                             pos_weight=pos_weight, reduction="none")
    value = loss[mask].mean()
    if rank_weight and logits.shape[1] == 1:
        positive = logits[(labels[:, 0] == 1), 0][:64].float()
        negative = logits[(labels[:, 0] == 0), 0][:64].float()
        if positive.numel() and negative.numel():
            value = value + rank_weight * F.softplus(negative[None, :] - positive[:, None]).mean()
    return value


# Verified in Bugaud (2026), section 2.4. Borrowing these settings does not turn
# the custom message-passing architectures into a reproduction of GIN-VN.
GNN_CONFIG_SOURCE = "https://arxiv.org/html/2603.20724v1#S2.SS4"


def legacy_candidates(model, dataset):
    from .policy import schedule_policy
    if dataset not in ("ogbg-molhiv", "ogbg-molpcba"):
        raise ValueError(dataset)
    is_nn = model in NN_MODELS
    if model not in (*NN_MODELS, *GNN_MODELS):
        raise ValueError(model)
    hiv = dataset == "ogbg-molhiv"
    epochs = (120 if hiv else 50) if is_nn else (150 if hiv else 50)
    base = {"model": model, "config_revision": "v5",
            "hidden": 384 if is_nn else 300, "layers": 3 if is_nn else 5,
            "dropout": 0.3 if is_nn else 0.5, "lr": 0.0005 if is_nn else 0.001,
            "optimizer": "AdamW" if is_nn else "Adam", "weight_decay": 0.0001 if is_nn else 1e-5,
            "max_epochs": epochs, "patience": max(20, (epochs + 2) // 3) if is_nn else 20,
            "cosine_t_max": epochs - 1, "min_epochs": epochs, "eta_min": 0.0,
            "batch_size": 1024 if is_nn else 256,
            "max_nodes": 4096 if model in GNN_MODELS[5:] else 16384,
            "pair_cells": (80000 if model in GNN_MODELS[-2:] else
                           150000 if model in GNN_MODELS[5:] else 1000000000),
            "amp": True, "fp32_retry": True, "max_nonfinite_batches": 100,
            "grad_clip": 1.0, "pos_weight": "sqrt" if hiv else "none",
            "rank_weight": 0.05 if hiv else 0.0,
            "cycles": 3, "relay_tokens": 8, "ablation": "none"}
    if not is_nn:
        base.update(virtual_node=True, pooling="mean", normalization="batch", residual=True,
                    head_layers=2, backbone_source=GNN_CONFIG_SOURCE)
    # The ranking coefficient, class weighting, AMP, packing limits, PCBA epoch
    # cap and protected scheduler are disclosed experimental/engineering choices.
    # Neither DeepAUC equivalence nor a resulting score is claimed.
    second = (dict(base, lr=0.0003, dropout=0.5, weight_decay=0.0003) if is_nn
              else dict(base, hidden=256, layers=8))
    for cfg in (base, second):
        schedule_policy(cfg, warn=False)
    return [base, second]


GRAPH_MODELS = (*GNN_MODELS, "ref_gin_virtual")

def candidate_configs(model, dataset):
    if model in GNN_MODELS:
        from .configs import dataset_candidates
        return dataset_candidates(model, dataset)
    if model == "ref_gin_virtual":
        from .reference import reference_config
        return [reference_config(dataset)]
    return legacy_candidates(model, dataset)
