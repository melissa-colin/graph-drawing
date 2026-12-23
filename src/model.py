"""The model: a recurrent GNN that places each node directly in pixels.

Adapted from CoRe-GD (Grötschla et al., ICLR 2024, MIT license, https://github.com/floriangroetschla/CoRe-GD):
get_mlp, GRUEdgeConv and the rewiring loop. Their sigmoid output is replaced by a soft-argmax over the
pixels of the image, so the positions are in pixels and always inside the frame.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_undirected

from data import Layout, frame_margin
from metrics import _crossing_pairs, ideal_length, node_graph, per_graph


@torch.no_grad()
def edge_defects(layout, graph):
    """The defects of each edge of a drawing, exact (E, 3): log(1 + number of edges it crosses), how close the
    nearest node it does not touch is (1 - d / (l / 4), clipped to [0, 1], l the ideal length), and
    log(length / l) clipped to [-2, 2]. The targets of the auxiliary head."""
    pos = layout.positions.detach()
    u, v = graph.edge_index.to(pos.device)
    index, num_graphs = node_graph(graph, pos.device)
    ell = ideal_length(layout, graph, index, num_graphs, pos)
    _, _, i, j = _crossing_pairs(Layout(pos, layout.width, layout.height), graph)
    crossings = torch.bincount(torch.cat((i, j)), minlength=u.numel()).to(pos.dtype)
    a, b = pos[u], pos[v]
    ab = b - a
    t = (((pos[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
    d = (a[None] + t[..., None] * ab[None] - pos[:, None]).norm(dim=-1)  # (N, E): node to edge
    nodes = torch.arange(pos.shape[0], device=pos.device)[:, None]
    other = (index[:, None] != index[u][None]) | (u[None] == nodes) | (v[None] == nodes)
    near = (1 - d.masked_fill(other, float("inf")).min(dim=0).values / (ell[index[u]] / 4)).clamp(0, 1)
    length = torch.log(ab.norm(dim=1).clamp_min(1e-6) / ell[index[u]]).clamp(-2, 2)
    return torch.stack((torch.log1p(crossings), near, length), dim=1)


def get_mlp(in_dim, hidden, depth, out_dim):
    layers = [nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.0)]
    for _ in range(depth):
        layers += [nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.0)]
    return nn.Sequential(*layers, nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim), nn.ReLU())


class GRUEdgeConv(MessagePassing):
    """Message = MLP(x_j, x_i), summed over the neighbors; the node state is updated by a GRU cell."""

    def __init__(self, dim, mlp_edge):
        super().__init__(aggr="add")
        self.rnn = nn.GRUCell(dim, dim)
        self.mlp_edge = mlp_edge

    def forward(self, x, edge_index):
        return self.rnn(self.propagate(edge_index, x=x), x)

    def message(self, x_j, x_i):
        return self.mlp_edge(torch.cat((x_j, x_i), dim=1))


def knn_edges(positions, batch, k):
    """Edges neighbor -> node to the k nearest nodes of each node in the drawing, inside its own graph."""
    n = positions.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=positions.device)
    dist = torch.cdist(positions, positions).masked_fill(batch[None, :] != batch[:, None], float("inf"))
    dist.fill_diagonal_(float("inf"))
    values, neighbors = dist.topk(k, dim=1, largest=False)
    targets = torch.arange(n, device=positions.device)[:, None].expand(-1, k)
    valid = torch.isfinite(values)  # a small graph has fewer than k other nodes
    return torch.stack((neighbors[valid], targets[valid]))


class SoftArgmaxHead(nn.Module):
    """Node state -> position in pixels: the mean of a probability distribution over the columns (x) and
    one over the rows (y). Continuous and differentiable, unlike an argmax, and inside the frame without its
    border (data.frame_margin, at least `margin`)."""

    # The weights of the score of a column are computed from its coordinate in pixels (not learned one per
    # column), so the softmax runs over the real columns of an image of any size.
    # Idea of LIIF (Chen, Liu and Wang, "Learning Continuous Image Representation with Local Implicit Image
    # Function", CVPR 2021, arXiv:2012.09161): a value computed from a continuous coordinate, at any resolution.
    # The coordinate goes through sines and cosines of periods from 4 px to 8192 px (wider than a 4K screen):
    # Fourier features (Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low
    # Dimensional Domains", NeurIPS 2020, arXiv:2006.10739), so that an MLP can tell close columns apart.
    def __init__(self, dim, margin, temperature=1.0, frequencies=16):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.register_buffer("periods", torch.logspace(2, 13, frequencies, base=2.0))
        # coordinate features -> weights (dim) and bias (1) of the score of that column / row
        self.weights_x = nn.Sequential(nn.Linear(2 * frequencies, dim), nn.ReLU(), nn.Linear(dim, dim + 1))
        self.weights_y = nn.Sequential(nn.Linear(2 * frequencies, dim), nn.ReLU(), nn.Linear(dim, dim + 1))

    def axis(self, h, size, weights, margin):
        centers = torch.linspace(margin, size - margin, steps=size, device=h.device)
        angles = 2 * math.pi * centers[:, None] / self.periods
        w = weights(torch.cat((angles.sin(), angles.cos()), dim=1))  # (size, dim + 1)
        scores = (h @ w[:, :-1].T + w[:, -1]) / self.temperature
        return (scores.softmax(dim=-1) * centers).sum(dim=-1)

    def forward(self, h, width, height):
        m = frame_margin(width, height, self.margin)
        return torch.stack((self.axis(h, width, self.weights_x, m), self.axis(h, height, self.weights_y, m)), dim=-1)


def inside(points, width, height, margin):
    """Points (..., 2) brought back inside the frame [margin, width - margin] x [margin, height - margin]."""
    return torch.stack((points[..., 0].clamp(margin, width - margin), points[..., 1].clamp(margin, height - margin)), dim=-1)


def fit_to_frame(positions, batch, width, height):
    """Each drawing centred, then enlarged by one factor (its shape kept) until it touches the frame: the centre
    and fill retouches of infer.draw, done by the model itself and differentiable, so that it trains with them."""
    num_graphs = int(batch.max()) + 1 if batch.numel() else 1
    m = frame_margin(width, height)
    lo = torch.stack([per_graph(positions[:, k], batch, num_graphs, "amin") for k in (0, 1)], dim=1)
    hi = torch.stack([per_graph(positions[:, k], batch, num_graphs, "amax") for k in (0, 1)], dim=1)
    room = positions.new_tensor([width - 2 * m, height - 2 * m])
    factor = (room / (hi - lo).clamp_min(1e-6)).amin(dim=1)
    middle = positions.new_tensor([width / 2, height / 2])
    return middle + (positions - ((lo + hi) / 2)[batch]) * factor[batch, None]


class LayoutModel(nn.Module):
    """encoder MLP -> rounds of [convs on the graph edges, then one conv on the kNN graph of the current
    drawing] -> last convs -> soft-argmax head."""

    def __init__(self, in_features, hidden, width, height, margin=4.0, temperature=1.0, iterations=5, knn_k=8,
                 convs_per_iteration=2, mlp_depth=2, hidden_factor=4, aux_head=False, frequencies=16, film=False,
                 fit=False):
        super().__init__()
        # the arguments, saved in the checkpoints to rebuild the model (infer.load_model)
        self.config = dict(in_features=in_features, hidden=hidden, width=width, height=height, margin=margin,
                           temperature=temperature, iterations=iterations, knn_k=knn_k,
                           convs_per_iteration=convs_per_iteration, mlp_depth=mlp_depth, hidden_factor=hidden_factor,
                           aux_head=aux_head, frequencies=frequencies, film=film, fit=fit)
        self.width, self.height, self.iterations, self.knn_k = width, height, iterations, knn_k
        self.fit = fit  # the drawing centred and enlarged to the frame as the last operation (fit_to_frame)
        wide = hidden_factor * hidden
        # + the image size (width, height), so the model knows the image it draws in: size conditioning as in
        # SDXL (Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis",
        # 2023, arXiv:2307.01952), which gives (height, width) to the model
        self.encoder = get_mlp(in_features + 2, wide, mlp_depth, hidden)
        conv = GRUEdgeConv(hidden, get_mlp(2 * hidden, wide, mlp_depth, hidden))
        self.convs = nn.ModuleList([copy.deepcopy(conv) for _ in range(convs_per_iteration)])  # reused every round
        self.conv_alt = copy.deepcopy(conv)  # on the kNN edges
        self.head = SoftArgmaxHead(hidden, margin, temperature, frequencies)  # width, height: the default size only
        # an auxiliary head predicts the defects of each edge (edge_defects) from the states of its two nodes, so
        # that they encode the edges
        self.aux_head = nn.Sequential(nn.Linear(3 * hidden, wide), nn.ReLU(), nn.Linear(wide, 3)) if aux_head else None
        self.aux_prediction = None
        # FiLM (Perez et al. 2018): the screen size gives a scale and a shift of the node states at every round,
        # not only at the input. Residual, on the normalized states and bounded (tanh), so that it cannot pile up
        # over the rounds (x * (1 + scale) each round grew some states 450 000 times); the last layer starts at 0,
        # so the model starts as without it
        self.film = nn.Sequential(nn.Linear(2, wide), nn.ReLU(), nn.Linear(wide, 2 * hidden)) if film else None
        if film:
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)

    def forward(self, graph, iterations=None, width=None, height=None):
        """graph: a GraphInput or a PyG batch. iterations: number of rounds (train.py draws it at random).
        width, height: size of the image in pixels (default: the one of the config), the same for the whole batch."""
        width, height = width or self.width, height or self.height
        edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes)
        batch = graph.batch if getattr(graph, "batch", None) is not None \
            else torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device)
        size = graph.x.new_tensor([width, height]).expand(graph.num_nodes, 2) / 1000  # in thousands of pixels
        x = self.encoder(torch.cat((graph.x, size), dim=1))
        scale, shift = self.film(size[:1]).chunk(2, dim=-1) if self.film is not None else (None, None)
        for _ in range((iterations or self.iterations) - 1):
            for conv in self.convs:
                x = conv(x, edge_index)
            if self.film is not None:
                x = x + scale.tanh() * F.layer_norm(x, x.shape[-1:]) + shift.tanh()
            with torch.no_grad():  # the intermediate drawing only picks the neighbors
                rewired = knn_edges(self.head(x, width, height), batch, self.knn_k)
            x = self.conv_alt(x, rewired)
        for conv in self.convs:
            x = conv(x, edge_index)
        if self.aux_head is not None:
            u, v = graph.edge_index
            self.aux_prediction = self.aux_head(torch.cat((x[u], x[v], (x[u] - x[v]).abs()), dim=1))
        positions = self.head(x, width, height)
        if self.fit:
            positions = fit_to_frame(positions, batch, width, height)
        return Layout(positions, width, height)

    def aux_loss(self, layout, graph):
        """Mean squared error of the predicted defects of each edge against the exact ones of the drawing."""
        return ((self.aux_prediction - edge_defects(layout, graph)) ** 2).mean()
