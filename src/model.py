"""The model: a recurrent GNN that places each node directly in pixels.

Adapted from CoRe-GD (Grötschla et al., ICLR 2024, MIT license, https://github.com/floriangroetschla/CoRe-GD):
get_mlp, GRUEdgeConv and the rewiring loop. Their sigmoid output is replaced by a soft-argmax over the
pixels of the image, so the positions are in pixels and always inside the frame.
"""
import copy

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

    def __init__(self, dim, width, height, margin, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.scores_x = nn.Linear(dim, width)
        self.scores_y = nn.Linear(dim, height)
        self.register_buffer("centers_x", torch.linspace(margin, width - margin, steps=width))
        self.register_buffer("centers_y", torch.linspace(margin, height - margin, steps=height))

    def forward(self, h):
        x = ((self.scores_x(h) / self.temperature).softmax(dim=-1) * self.centers_x).sum(dim=-1)
        y = ((self.scores_y(h) / self.temperature).softmax(dim=-1) * self.centers_y).sum(dim=-1)
        return torch.stack((x, y), dim=-1)


class LayoutModel(nn.Module):
    """encoder MLP -> rounds of [convs on the graph edges, then one conv on the kNN graph of the current
    drawing] -> last convs -> soft-argmax head."""

    def __init__(self, in_features, hidden, width, height, margin=4.0, temperature=1.0, iterations=5, knn_k=8,
                 convs_per_iteration=2, mlp_depth=2, hidden_factor=4):
        super().__init__()
        # the arguments, saved in the checkpoints to rebuild the model (infer.load_model)
        self.config = dict(in_features=in_features, hidden=hidden, width=width, height=height, margin=margin,
                           temperature=temperature, iterations=iterations, knn_k=knn_k,
                           convs_per_iteration=convs_per_iteration, mlp_depth=mlp_depth, hidden_factor=hidden_factor)
        self.width, self.height, self.iterations, self.knn_k = width, height, iterations, knn_k
        wide = hidden_factor * hidden
        self.encoder = get_mlp(in_features, wide, mlp_depth, hidden)
        conv = GRUEdgeConv(hidden, get_mlp(2 * hidden, wide, mlp_depth, hidden))
        self.convs = nn.ModuleList([copy.deepcopy(conv) for _ in range(convs_per_iteration)])  # reused every round
        self.conv_alt = copy.deepcopy(conv)  # on the kNN edges
        self.head = SoftArgmaxHead(hidden, width, height, margin, temperature)

    def forward(self, graph, iterations=None):
        """graph: a GraphInput or a PyG batch. iterations: number of rounds (train.py draws it at random)."""
        edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes)
        batch = graph.batch if getattr(graph, "batch", None) is not None \
            else torch.zeros(graph.num_nodes, dtype=torch.long, device=graph.x.device)
        x = self.encoder(graph.x)
        for _ in range((iterations or self.iterations) - 1):
            for conv in self.convs:
                x = conv(x, edge_index)
            with torch.no_grad():  # the intermediate drawing only picks the neighbors
                rewired = knn_edges(self.head(x), batch, self.knn_k)
            x = self.conv_alt(x, rewired)
        for conv in self.convs:
            x = conv(x, edge_index)
        return Layout(self.head(x), self.width, self.height)
