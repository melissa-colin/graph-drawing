"""The model: a recurrent GNN that places each node directly in pixels.

Adapted from CoRe-GD (Grötschla et al., ICLR 2024, MIT license, https://github.com/floriangroetschla/CoRe-GD):
get_mlp, GRUEdgeConv and the rewiring loop. Their sigmoid output is replaced by a soft-argmax over the
pixels of the image, so the positions are in pixels and always inside the frame.
"""
import copy
# ---------- modif ------------
import math
# ---------- fin modif ------------

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_undirected

from data import Layout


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
    one over the rows (y). Continuous and differentiable, unlike an argmax, and inside [margin, size - margin]."""

    # ---------- modif ------------
    # The score of a column is no longer a learned weight per column (500 columns, fixed): its weights are
    # computed from the column's coordinate in pixels, so the softmax runs over the real columns of any image.
    # Idea of LIIF (Chen, Liu and Wang, "Learning Continuous Image Representation with Local Implicit Image
    # Function", CVPR 2021, arXiv:2012.09161): a value computed from a continuous coordinate, at any resolution.
    # The coordinate goes through sines and cosines of periods from 4 px to 8192 px (wider than a 4K screen):
    # Fourier features (Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low
    # Dimensional Domains", NeurIPS 2020, arXiv:2006.10739), so that an MLP can tell close columns apart.
    # def __init__(self, dim, width, height, margin, temperature=1.0):
    #     super().__init__()
    #     self.temperature = temperature
    #     self.margin = margin
    #     self.scores_x = nn.Linear(dim, width)
    #     self.scores_y = nn.Linear(dim, height)
    #     self.register_buffer("centers_x", torch.linspace(margin, width - margin, steps=width))
    #     self.register_buffer("centers_y", torch.linspace(margin, height - margin, steps=height))
    #
    # def forward(self, h):
    #     x = ((self.scores_x(h) / self.temperature).softmax(dim=-1) * self.centers_x).sum(dim=-1)
    #     y = ((self.scores_y(h) / self.temperature).softmax(dim=-1) * self.centers_y).sum(dim=-1)
    #     return torch.stack((x, y), dim=-1)
    def __init__(self, dim, margin, temperature=1.0, frequencies=16):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.register_buffer("periods", torch.logspace(2, 13, frequencies, base=2.0))
        # coordinate features -> weights (dim) and bias (1) of the score of that column / row
        self.weights_x = nn.Sequential(nn.Linear(2 * frequencies, dim), nn.ReLU(), nn.Linear(dim, dim + 1))
        self.weights_y = nn.Sequential(nn.Linear(2 * frequencies, dim), nn.ReLU(), nn.Linear(dim, dim + 1))

    def axis(self, h, size, weights):
        centers = torch.linspace(self.margin, size - self.margin, steps=size, device=h.device)
        angles = 2 * math.pi * centers[:, None] / self.periods
        w = weights(torch.cat((angles.sin(), angles.cos()), dim=1))  # (size, dim + 1)
        scores = (h @ w[:, :-1].T + w[:, -1]) / self.temperature
        return (scores.softmax(dim=-1) * centers).sum(dim=-1)

    def forward(self, h, width, height):
        return torch.stack((self.axis(h, width, self.weights_x), self.axis(h, height, self.weights_y)), dim=-1)
    # ---------- fin modif ------------


# ---------- modif ------------
# Curved edges (waypoints). Idea and first version: Quentin (WaypointHead, waypoints.py, on main).
# Simplified: the waypoints sit at fixed places along the edge, only their offsets are learned, and an
# offset is a fraction of the edge's length, so a bend has the same shape on a small and on a 4K screen.
BEND = 0.5  # largest offset of a waypoint, as a fraction of the edge's length (about 45 degrees at the middle)


def place_waypoints(a, b, offsets):
    """Ends a, b (E, 2) of the edges and offsets (E, K) -> waypoints (E, K, 2): waypoint k at (k + 1) / (K + 1)
    of the segment, moved perpendicular to it by offset times the length of the edge."""
    k = offsets.shape[1]
    t = torch.arange(1, k + 1, device=a.device, dtype=a.dtype) / (k + 1)
    ab = b - a
    normal = torch.stack((-ab[:, 1], ab[:, 0]), dim=1)  # perpendicular, as long as the edge
    return a[:, None] + t[None, :, None] * ab[:, None] + offsets[..., None] * normal[:, None]


def waypoint_offsets(a, b, waypoints):
    """Inverse of place_waypoints: the offsets (E, K) of the waypoints (E, K, 2)."""
    ab = b - a
    normal = torch.stack((-ab[:, 1], ab[:, 0]), dim=1)
    return ((waypoints - a[:, None]) * normal[:, None]).sum(-1) / (ab * ab).sum(-1, keepdim=True).clamp_min(1e-12)


class WaypointHead(nn.Module):
    """The two ends of an edge -> the offsets of its `count` waypoints, in [-BEND, BEND]. The model chooses
    how many of them bend, and how much: an offset of 0 leaves the waypoint on the segment (no bend). The
    last layer starts at 0: the edges start straight."""

    def __init__(self, dim, count):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, count))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h, positions, edge_index):
        u, v = edge_index
        offsets = BEND * torch.tanh(self.mlp(torch.cat((h[u], h[v]), dim=1)))
        return place_waypoints(positions[u], positions[v], offsets)
# ---------- fin modif ------------


class LayoutModel(nn.Module):
    """encoder MLP -> rounds of [convs on the graph edges, then one conv on the kNN graph of the current
    drawing] -> last convs -> soft-argmax head."""

    # ---------- modif ------------
    # def __init__(self, in_features, hidden, width, height, margin=4.0, temperature=1.0, iterations=5, knn_k=8,
    #              convs_per_iteration=2, mlp_depth=2, hidden_factor=4):
    def __init__(self, in_features, hidden, width, height, margin=4.0, temperature=1.0, iterations=5, knn_k=8,
                 convs_per_iteration=2, mlp_depth=2, hidden_factor=4, waypoints=0):
        """waypoints: waypoints per edge (curved edges), 0 for straight edges."""
    # ---------- fin modif ------------
        super().__init__()
        # the arguments, saved in the checkpoints to rebuild the model (infer.load_model)
        # ---------- modif ------------
        # self.config = dict(in_features=in_features, hidden=hidden, width=width, height=height, margin=margin,
        #                    temperature=temperature, iterations=iterations, knn_k=knn_k,
        #                    convs_per_iteration=convs_per_iteration, mlp_depth=mlp_depth, hidden_factor=hidden_factor)
        self.config = dict(in_features=in_features, hidden=hidden, width=width, height=height, margin=margin,
                           temperature=temperature, iterations=iterations, knn_k=knn_k,
                           convs_per_iteration=convs_per_iteration, mlp_depth=mlp_depth, hidden_factor=hidden_factor,
                           waypoints=waypoints)
        # ---------- fin modif ------------
        self.width, self.height, self.iterations, self.knn_k = width, height, iterations, knn_k
        wide = hidden_factor * hidden
        # ---------- modif ------------
        # self.encoder = get_mlp(in_features, wide, mlp_depth, hidden)
        # + the image size (width, height), so the model knows the image it draws in: size conditioning as in
        # SDXL (Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis",
        # 2023, arXiv:2307.01952), which gives (height, width) to the model
        self.encoder = get_mlp(in_features + 2, wide, mlp_depth, hidden)
        # ---------- fin modif ------------
        conv = GRUEdgeConv(hidden, get_mlp(2 * hidden, wide, mlp_depth, hidden))
        self.convs = nn.ModuleList([copy.deepcopy(conv) for _ in range(convs_per_iteration)])  # reused every round
        self.conv_alt = copy.deepcopy(conv)  # on the kNN edges
        # ---------- modif ------------
        # self.head = SoftArgmaxHead(hidden, width, height, margin, temperature)
        self.head = SoftArgmaxHead(hidden, margin, temperature)  # width, height: the default size only
        self.waypoint_head = WaypointHead(hidden, waypoints) if waypoints > 0 else None
        # ---------- fin modif ------------

    # ---------- modif ------------
    # def forward(self, graph, iterations=None):
    #     """graph: a GraphInput or a PyG batch. iterations: number of rounds (train.py draws it at random)."""
    def forward(self, graph, iterations=None, width=None, height=None):
        """graph: a GraphInput or a PyG batch. iterations: number of rounds (train.py draws it at random).
        width, height: size of the image in pixels (default: the one of the config), the same for the whole batch."""
        width, height = width or self.width, height or self.height
    # ---------- fin modif ------------
        edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes)
        batch = graph.batch if getattr(graph, "batch", None) is not None \
            else torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device)
        # ---------- modif ------------
        # x = self.encoder(graph.x)
        size = graph.x.new_tensor([width, height]).expand(graph.num_nodes, 2) / 1000  # in thousands of pixels
        x = self.encoder(torch.cat((graph.x, size), dim=1))
        # ---------- fin modif ------------
        for _ in range((iterations or self.iterations) - 1):
            for conv in self.convs:
                x = conv(x, edge_index)
            with torch.no_grad():  # the intermediate drawing only picks the neighbors
                # ---------- modif ------------
                # rewired = knn_edges(self.head(x), batch, self.knn_k)
                rewired = knn_edges(self.head(x, width, height), batch, self.knn_k)
                # ---------- fin modif ------------
            x = self.conv_alt(x, rewired)
        for conv in self.convs:
            x = conv(x, edge_index)
        # ---------- modif ------------
        # return Layout(self.head(x), self.width, self.height)
        positions = self.head(x, width, height)
        if self.waypoint_head is None:
            return Layout(positions, width, height)
        # graph.edge_index (not the undirected one): the metrics read the waypoints in this order
        waypoints = self.waypoint_head(x, positions, graph.edge_index)
        m = self.head.margin
        waypoints = torch.stack((waypoints[..., 0].clamp(m, width - m), waypoints[..., 1].clamp(m, height - m)), dim=-1)
        return Layout(positions, width, height, waypoints)
        # ---------- fin modif ------------
