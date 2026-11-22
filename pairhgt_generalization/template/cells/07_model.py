# --- Model: GPS baseline (port of the official GatedGCNLayer, GPSLayer and FeatureEncoder with RWSE or LapPE, linear or SAN head) and PairHGT = the same model + a small pair channel ---

class GatedGCNLayer(nn.Module):
    """graphgps/layer/gatedgcn_layer.py (residual=True). Messages flow source j -> target i:
    e_ij = D x_i + E x_j + C e;  sigma = sigmoid(e_ij);  x_i' = A x_i + sum_j sigma*B x_j / (sum_j sigma + 1e-6)."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.A, self.B, self.C, self.D, self.E = (nn.Linear(dim, dim) for _ in range(5))
        self.bn_node_x = nn.BatchNorm1d(dim)
        self.bn_edge_e = nn.BatchNorm1d(dim)
        self.dropout = dropout

    def forward(self, x, edge_index, e):
        src, dst = edge_index[0], edge_index[1]
        Ax, Bx, Dx, Ex, Ce = self.A(x), self.B(x), self.D(x), self.E(x), self.C(e)
        e_ij = Dx[dst] + Ex[src] + Ce
        sigma = torch.sigmoid(e_ij)
        num = torch.zeros_like(x).index_add_(0, dst, sigma * Bx[src])
        den = torch.zeros_like(x).index_add_(0, dst, sigma)
        h = Ax + num / (den + 1e-6)
        h = F.dropout(F.relu(self.bn_node_x(h)), self.dropout, self.training)
        e_new = F.dropout(F.relu(self.bn_edge_e(e_ij)), self.dropout, self.training)
        return x + h, e + e_new


class GPSLayer(nn.Module):
    """graphgps/layer/gps_layer.py with local_gnn_type=CustomGatedGCN, global_model_type=Transformer, batch_norm=True, layer_norm=False."""
    def __init__(self, dim, heads, dropout, attn_dropout):
        super().__init__()
        self.local_model = GatedGCNLayer(dim, dropout)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=attn_dropout, batch_first=True)
        self.norm1_local = nn.BatchNorm1d(dim)
        self.norm1_attn = nn.BatchNorm1d(dim)
        self.norm2 = nn.BatchNorm1d(dim)
        self.dropout_attn = nn.Dropout(dropout)
        self.ff_linear1 = nn.Linear(dim, dim * 2)
        self.ff_linear2 = nn.Linear(dim * 2, dim)
        self.ff_dropout1 = nn.Dropout(dropout)
        self.ff_dropout2 = nn.Dropout(dropout)

    def forward(self, x, edge_index, e, batch_idx):
        h_in1 = x
        h_local, e = self.local_model(x, edge_index, e)          # residual + dropout are inside the GatedGCN layer
        h_local = self.norm1_local(h_local)
        h_dense, mask = to_dense_batch(x, batch_idx)
        h_attn = self.self_attn(h_dense, h_dense, h_dense, key_padding_mask=~mask, need_weights=False)[0][mask]
        h_attn = self.norm1_attn(h_in1 + self.dropout_attn(h_attn))
        h = h_local + h_attn
        h = h + self.ff_dropout2(self.ff_linear2(self.ff_dropout1(F.relu(self.ff_linear1(h)))))
        return self.norm2(h), e


class LapPEDeepSet(nn.Module):
    """graphgps/encoder/laplace_pos_encoder.py with model 'DeepSet', raw_norm_type 'none', post_layers 0 and expand_x False (inside
    Concat2NodeEncoder): per node, the k (eigenvector value, eigenvalue) pairs go through Linear(2, 2 d) -> ReLU -> Linear(2 d, d) -> ReLU
    (layers = 2), padded entries are zeroed, then summed over the k eigenvectors. One random sign per eigenvector, training mode only."""
    def __init__(self, k, dim_pe, n_layers):
        super().__init__()
        self.k = int(k)
        self.linear_A = nn.Linear(2, dim_pe)            # created first and replaced below when n_layers > 1, exactly as the official constructor (same initialisation order)
        layers = []
        if n_layers == 1:
            layers.append(nn.ReLU())
        else:
            self.linear_A = nn.Linear(2, 2 * dim_pe)
            layers.append(nn.ReLU())
            for _ in range(n_layers - 2):
                layers += [nn.Linear(2 * dim_pe, 2 * dim_pe), nn.ReLU()]
            layers += [nn.Linear(2 * dim_pe, dim_pe), nn.ReLU()]
        self.pe_encoder = nn.Sequential(*layers)

    def forward(self, EigVecs, EigVals):
        dt = self.linear_A.weight.dtype
        EigVecs, EigVals = EigVecs.to(dt), EigVals.to(dt)
        if self.training:
            sign_flip = torch.rand(EigVecs.size(1), device=EigVecs.device)
            sign_flip[sign_flip >= 0.5] = 1.0
            sign_flip[sign_flip < 0.5] = -1.0
            EigVecs = EigVecs * sign_flip.unsqueeze(0).to(dt)
        pos_enc = torch.cat((EigVecs.unsqueeze(2), EigVals), dim=2)      # (nodes, k, 2)
        empty_mask = torch.isnan(pos_enc)
        pos_enc[empty_mask] = 0
        pos_enc = self.pe_encoder(self.linear_A(pos_enc))                 # (nodes, k, dim_pe)
        pos_enc = pos_enc.clone().masked_fill_(empty_mask[:, :, 0].unsqueeze(2), 0.)
        return torch.sum(pos_enc, 1, keepdim=False)                       # (nodes, dim_pe)


def make_inputs(m, rc):
    """FeatureEncoder of GraphGPS: Concat2NodeEncoder(Atom + RWSE or LapPE; the atom embedding gets dim_hidden - dim_pe dims) and the Bond encoder."""
    dim = rc["dim_hidden"]
    m.node_pe = rc["node_pe"]
    if rc["node_pe"] == "rwse":
        pe = rc["rwse_dim"]
        m.atom_encoder = AtomEncoder(dim - pe)
        m.rwse_norm = nn.BatchNorm1d(rc["rwse_steps"])         # posenc_RWSE.raw_norm_type: BatchNorm
        m.rwse_encoder = nn.Linear(rc["rwse_steps"], pe)       # posenc_RWSE.model: Linear
    elif rc["node_pe"] == "lappe":
        pe = rc["lap_dim"]
        m.atom_encoder = AtomEncoder(dim - pe)
        m.lap_encoder = LapPEDeepSet(rc["lap_k"], pe, rc["lap_layers"])
    else:
        raise ValueError(f"unknown node_pe {rc['node_pe']!r}")
    m.bond_encoder = BondEncoder(dim)

def encode_inputs(m, data):
    h = m.atom_encoder(data.x.long())
    if m.node_pe == "rwse":
        pe = m.rwse_encoder(m.rwse_norm(data.pestat_RWSE.to(m.rwse_encoder.weight.dtype)))
    else:
        pe = m.lap_encoder(data.EigVecs, data.EigVals)
    return torch.cat([h, pe], dim=1), m.bond_encoder(data.edge_attr.long())

def make_head(rc):
    """gnn.head: 'linear' = GraphGym's GNNGraphHead with layers_post_mp 1 (one linear layer); 'san' = graphgps/head/san_graph.py with
    L = 2 hidden layers whose width halves (64 -> 32 -> 16 -> tasks). GraphGPS builds the SAN head as GNNHead(dim_in, dim_out), so L is
    always the class default 2 (its config comment says layers_post_mp is not used by this head)."""
    dim, T = rc["dim_hidden"], rc["num_tasks"]
    if rc["head"] == "linear":
        return nn.Linear(dim, T)
    if rc["head"] == "san":
        L, mods = 2, []
        for l in range(L):
            mods += [nn.Linear(dim // 2 ** l, dim // 2 ** (l + 1)), nn.ReLU()]
        mods.append(nn.Linear(dim // 2 ** L, T))
        return nn.Sequential(*mods)
    raise ValueError(f"unknown head {rc['head']!r}")


class GPSModel(nn.Module):
    """GPS baseline. with_head=False returns the pooled graph embedding."""
    def __init__(self, rc, with_head=True):
        super().__init__()
        dim = rc["dim_hidden"]
        self.rc, self.emb_dim = rc, dim
        make_inputs(self, rc)
        self.layers = nn.ModuleList([GPSLayer(dim, rc["n_heads"], rc["dropout"], rc["attn_dropout"]) for _ in range(rc["layers"])])
        self.post_mp = make_head(rc) if with_head else None

    def embed(self, data):
        x, e = encode_inputs(self, data)
        for layer in self.layers:
            x, e = layer(x, data.edge_index, e, data.batch)
        return global_mean_pool(x, data.batch)                   # graph_pooling: mean

    def forward(self, data):
        return self.post_mp(self.embed(data))


# ======================================= pair channel (PairHGT) =======================================
class Chunk:
    """A group of graphs of similar size: idx (B, N) holds the node ids (pad = n_nodes), mask (B, N) the real nodes, er/ecs/ecd the bonds as (graph row, source col, target col), eid the bond ids."""
    pass

class PairPlan:
    """Splits a batch into size-sorted chunks with at most `budget` pair cells each (so padding stays small and one large graph cannot blow up a whole batch).
    Works from batch.batch only (node order does not matter). out[node] = cat(chunk values)[inv]. counts / spd_off: nodes per graph and the
    offset of each graph's n x n block in the batch's cached bucket array."""
    def __init__(self, batch_vec, edge_index, budget):
        dev, n = batch_vec.device, batch_vec.numel()
        counts = torch.bincount(batch_vec)
        G = counts.numel()
        self.G = G
        self.counts = counts
        self.spd_off = torch.cumsum(counts * counts, 0) - counts * counts
        order_nodes = torch.argsort(batch_vec, stable=True)
        starts = torch.cumsum(counts, 0) - counts
        gsort = torch.argsort(counts, stable=True)
        cs = counts[gsort].tolist()
        bounds, pos = [], 0
        while pos < G:
            end = pos + 1
            while end < G and (end + 1 - pos) * cs[end] ** 2 <= budget:
                end += 1
            bounds.append((pos, end)); pos = end
        node2chunk = torch.empty(n, dtype=torch.long, device=dev)
        node_row = torch.empty(n + 1, dtype=torch.long, device=dev)
        node_col = torch.empty(n + 1, dtype=torch.long, device=dev)
        self.chunks, flats = [], []
        for ci, (a, b) in enumerate(bounds):
            g = gsort[a:b]
            N = cs[b - 1]
            ar = torch.arange(N, device=dev)
            mask = ar[None, :] < counts[g][:, None]
            raw = starts[g][:, None] + ar[None, :]
            idx = torch.where(mask, order_nodes[raw.clamp(max=n - 1)], torch.full_like(raw, n))
            ch = Chunk(); ch.idx, ch.mask, ch.N, ch.B = idx, mask, N, b - a
            ch.g = g                                                     # graph ids (in the batch) of the rows of this chunk
            rows, cols = mask.nonzero(as_tuple=True)
            nodes = idx[mask]
            node2chunk[nodes] = ci; node_row[nodes] = rows; node_col[nodes] = cols
            flats.append(nodes)
            self.chunks.append(ch)
        self.inv = torch.argsort(torch.cat(flats))
        src, dst = edge_index[0], edge_index[1]
        ech = node2chunk[src]
        eorder = torch.argsort(ech, stable=True)
        sizes = torch.bincount(ech, minlength=len(self.chunks)).tolist()
        off = 0
        for ch, sz in zip(self.chunks, sizes):
            eid = eorder[off:off + sz]; off += sz
            ch.eid = eid
            ch.er, ch.ecs, ch.ecd = node_row[src[eid]], node_col[src[eid]], node_col[dst[eid]]
        self.E = int(edge_index.size(1))

@torch.no_grad()
def shortest_path_buckets(ch, spd_max):
    """(B, N, N) long: 0 = same atom, 1..spd_max = hops, spd_max + 1 = farther or disconnected. Breadth-first by boolean matrix products (molpcba code, used for molhiv)."""
    B, N = ch.B, ch.N
    dev = ch.idx.device
    A = torch.zeros(B, N, N, device=dev)
    A[ch.er, ch.ecs, ch.ecd] = 1.0
    eye = torch.eye(N, dtype=torch.bool, device=dev)[None].expand(B, N, N)
    spd = torch.full((B, N, N), spd_max + 1, dtype=torch.long, device=dev)
    spd[eye] = 0
    seen, front = eye.clone(), eye.float()
    for k in range(1, spd_max + 1):
        nxt = (torch.bmm(front, A) > 0) & ~seen
        if not bool(nxt.any()):
            break
        spd[nxt] = k
        seen |= nxt
        front = nxt.float()
    return spd

@torch.no_grad()
def cached_buckets(ch, plan, data, far):
    """(B, N, N) long bucket ids gathered from the cached per-graph matrices (Peptides): data.spd holds each graph's n x n block (row-major,
    in the graph's own node order), data.lid each node's index inside its graph, so the gather is correct for any node order of the batch.
    Padded cells get the 'far' bucket (they are masked everywhere downstream)."""
    lid = torch.cat([data.lid.long(), data.lid.new_zeros(1).long()])
    L = lid[ch.idx]                                                    # (B, N) local node ids (0 on padding)
    n = plan.counts[ch.g]
    off = plan.spd_off[ch.g]
    fi = off[:, None, None] + L[:, :, None] * n[:, None, None] + L[:, None, :]
    pm = ch.mask[:, :, None] & ch.mask[:, None, :]
    b = data.spd[torch.where(pm, fi, torch.zeros_like(fi))].long()
    return torch.where(pm, b, torch.full_like(b, far))

class TripletAgg(nn.Module):
    """TGT-Ag style triplet aggregation on the pair embedding p (B, N, N, d). Not used by either arm here (no triplets); kept so the pair layer is the molpcba code."""
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh, self.d = heads, d // heads, d
        self.ln = nn.LayerNorm(d)
        self.bg = nn.Linear(d, 4 * heads)
        self.v = nn.Linear(d, 2 * d)
        self.out = nn.Linear(2 * d, d)

    def forward(self, p, mask):
        B, N = p.shape[0], p.shape[1]
        z = self.ln(p)
        b_in, g_in, b_out, g_out = self.bg(z).view(B, N, N, 4, self.h).unbind(3)
        v_in, v_out = self.v(z).view(B, N, N, 2, self.h, self.dh).unbind(3)
        neg = (~mask)[:, None, :, None]
        w_in = torch.softmax(b_in.masked_fill(neg, float("-inf")), dim=2) * torch.sigmoid(g_in)
        w_out = torch.softmax(b_out.masked_fill(neg, float("-inf")), dim=2) * torch.sigmoid(g_out)
        u_in = torch.einsum("bikh,bkjhd->bijhd", w_in, v_in)
        u_out = torch.einsum("bjkh,bikhd->bijhd", w_out, v_out)
        return self.out(torch.cat([u_in.reshape(B, N, N, self.d), u_out.reshape(B, N, N, self.d)], dim=-1))

class PairGPSLayer(GPSLayer):
    """GPSLayer whose global attention (same parameters as nn.MultiheadAttention) also reads a pair channel: the pair embedding adds a bias to the attention scores,
    the scores are written back into the pair embedding, then a small pair feed-forward. The GPS node path is otherwise unchanged (molpcba code).
    pair_checkpoint=True recomputes each chunk's pair computation in the backward pass (torch.utils.checkpoint, random state preserved): same values and
    gradients, less memory, more time. It is only switched on where the worst batch would not fit otherwise (Peptides)."""
    def __init__(self, dim, heads, dropout, attn_dropout, pair_dim, triplet, triplet_heads, pair_dropout, value_gate=False, pair_bias=True, pair_checkpoint=False):
        super().__init__(dim, heads, dropout, attn_dropout)
        self.heads, self.attn_dropout, self.pair_dropout, self.value_gate = heads, attn_dropout, pair_dropout, value_gate
        self.pair_checkpoint = bool(pair_checkpoint)
        if value_gate:                                  # one scalar gate per head per pair (EGT): starts at sigmoid(2) = 0.88 (a near-identity multiplier, NOT a no-op) and is learned
            self.gate_proj = nn.Linear(pair_dim, heads)
            nn.init.zeros_(self.gate_proj.weight); nn.init.constant_(self.gate_proj.bias, 2.0)
        self.pair_ln = nn.LayerNorm(pair_dim)
        self.bias_proj = nn.Linear(pair_dim, heads) if pair_bias else None
        self.logit_proj = nn.Linear(heads, pair_dim)
        self.trip = TripletAgg(pair_dim, triplet_heads) if triplet else None
        self.pair_ln2 = nn.LayerNorm(pair_dim)
        self.pair_ff1 = nn.Linear(pair_dim, 2 * pair_dim)
        self.pair_ff2 = nn.Linear(2 * pair_dim, pair_dim)

    def scores(self, hd, p):
        """Scaled dot-product scores (B, H, N, N) of the standard attention (+ pair bias if p is given) and the values (B, H, N, dh)."""
        B, N, D = hd.shape
        H = self.heads
        qkv = F.linear(hd, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias).view(B, N, 3, H, D // H)
        q, k, v = (t.permute(0, 2, 1, 3) for t in qkv.unbind(2))
        s = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)
        if p is not None and self.bias_proj is not None:
            s = s + self.bias_proj(self.pair_ln(p)).permute(0, 3, 1, 2)
        return s, v

    def mix(self, s, v, mask, gate=None):
        B, H, N, _ = s.shape
        a = torch.softmax(s.masked_fill(~mask[:, None, None, :], float("-inf")), dim=-1)
        a = F.dropout(a, self.attn_dropout, self.training)
        if gate is not None:                                  # out_i = sum_j a_ij * sigmoid(W p_ij) * v_j
            a = a * torch.sigmoid(gate)
        return self.self_attn.out_proj((a @ v).transpose(1, 2).reshape(B, N, H * v.size(-1)))

    def chunk_step(self, hd, p, mask):
        """One chunk: attention output of its real nodes and the updated pair state (the molpcba loop body, unchanged)."""
        s, v = self.scores(hd, p)
        g = self.gate_proj(self.pair_ln(p)).permute(0, 3, 1, 2) if self.value_gate else None
        out = self.mix(s, v, mask, g)[mask]
        p = p + F.dropout(self.logit_proj(s.permute(0, 2, 3, 1)), self.pair_dropout, self.training)
        if self.trip is not None:
            p = p + F.dropout(self.trip(p, mask), self.pair_dropout, self.training)
        p = p + F.dropout(self.pair_ff2(F.relu(self.pair_ff1(self.pair_ln2(p)))), self.pair_dropout, self.training)
        pm = (mask[:, :, None] & mask[:, None, :])[..., None]
        return out, p * pm                                             # padded cells stay exactly zero

    def forward(self, x, edge_index, e, plan, pstate):
        h_in1 = x
        h_local, e = self.local_model(x, edge_index, e)
        h_local = self.norm1_local(h_local)
        xpad = torch.cat([x, x.new_zeros(1, x.size(1))])
        outs, new_state = [], []
        use_ckpt = self.pair_checkpoint and self.training and torch.is_grad_enabled()
        for ch, p in zip(plan.chunks, pstate):
            hd = xpad[ch.idx]
            if use_ckpt:
                o, p = torch.utils.checkpoint.checkpoint(self.chunk_step, hd, p, ch.mask, use_reentrant=False, preserve_rng_state=True)
            else:
                o, p = self.chunk_step(hd, p, ch.mask)
            outs.append(o)
            new_state.append(p)
        h_attn = torch.cat(outs)[plan.inv]
        h_attn = self.norm1_attn(h_in1 + self.dropout_attn(h_attn))
        h = h_local + h_attn
        h = h + self.ff_dropout2(self.ff_linear2(self.ff_dropout1(F.relu(self.ff_linear1(h)))))
        return self.norm2(h), e, new_state


class GPSTAModel(nn.Module):
    """GPS + pair channel (PairHGT: pair bias + score write-back + value gate, no triplets)."""
    def __init__(self, rc, with_head=True):
        super().__init__()
        dim, dp = rc["dim_hidden"], rc["pair_dim"]
        self.rc, self.emb_dim = rc, dim
        make_inputs(self, rc)
        self.pair_spd = nn.Embedding(rc["n_spd_buckets"], dp)
        self.pair_bond = BondEncoder(dp)
        self.layers = nn.ModuleList([PairGPSLayer(dim, rc["n_heads"], rc["dropout"], rc["attn_dropout"], dp, i in rc["triplet_layers"], rc["triplet_heads"], rc["pair_dropout"],
                                                  rc.get("value_gate", False), rc.get("pair_bias", True), rc.get("pair_checkpoint", False))
                                     for i in range(rc["layers"])])
        self.post_mp = make_head(rc) if with_head else None

    def buckets(self, ch, plan, data):
        if self.rc["spd_mode"] == "cached":
            return cached_buckets(ch, plan, data, self.rc["n_spd_buckets"] - 1)
        return shortest_path_buckets(ch, self.rc["spd_max"])

    def init_pairs(self, plan, data):
        out = []
        bond = self.pair_bond(data.edge_attr.long())
        for ch in plan.chunks:
            p = self.pair_spd(self.buckets(ch, plan, data))
            out.append(p.index_put((ch.er, ch.ecs, ch.ecd), bond[ch.eid], accumulate=True))
        return out

    def embed(self, data):
        x, e = encode_inputs(self, data)
        plan = PairPlan(data.batch, data.edge_index, self.rc["pair_cell_budget"])
        pstate = self.init_pairs(plan, data)
        for layer in self.layers:
            x, e, pstate = layer(x, data.edge_index, e, plan, pstate)
        return global_mean_pool(x, data.batch)

    def forward(self, data):
        return self.post_mp(self.embed(data))


def build_model(rc):
    return GPSTAModel(rc, with_head=True) if rc.get("pair_channel") else GPSModel(rc, with_head=True)

def count_params(m):
    return sum(p.numel() for p in m.parameters())

BASE_PARAMS_REPRO = count_params(GPSModel(build_cfg("GPS_ema")))     # the GPS arm on THIS dataset

def param_breakdown(m):
    total = count_params(m)
    head = sum(p.numel() for p in m.post_mp.parameters())
    pair = sum(p.numel() for n_, p in m.named_parameters() if n_.startswith(("pair_spd", "pair_bond")) or any(k in n_ for k in (".pair_", ".bias_proj", ".logit_proj", ".trip.", ".gate_proj")))
    return dict(total=total, trainable=sum(p.numel() for p in m.parameters() if p.requires_grad), gps_encoder=total - head - pair, final_head=head,
                pair_channel=pair, extra_vs_gps_baseline=total - BASE_PARAMS_REPRO)

_probe = build_model(CFG)
_pb = param_breakdown(_probe)
_gap = BASE_PARAMS_REPRO - PUBLISHED["params"]
print(f"GPS on {DATASET}: {BASE_PARAMS_REPRO:,} parameters; published {PUBLISHED['params']:,} ({_gap:+,}, {100 * _gap / PUBLISHED['params']:+.3f}%). {PARAMS_NOTE}")
assert abs(_gap) <= 0.001 * PUBLISHED["params"], "the GPS port differs from the published parameter count by more than 0.1%"
print(f"{MODEL_LABEL}: {_pb['total']:,} parameters = GPS {BASE_PARAMS_REPRO:,} + {_pb['extra_vs_gps_baseline']:,} "
      f"({100 * _pb['extra_vs_gps_baseline'] / BASE_PARAMS_REPRO:.2f}%), of which the pair channel {_pb['pair_channel']:,}")
if EXPECTED_PARAMS.get(ARM):
    assert _pb["total"] == EXPECTED_PARAMS[ARM], f"arm {ARM}: {_pb['total']:,} parameters, expected {EXPECTED_PARAMS[ARM]:,}: the architecture switches are wrong"
    print(f"parameter count matches the expected {EXPECTED_PARAMS[ARM]:,} for arm {ARM}")
del _probe
