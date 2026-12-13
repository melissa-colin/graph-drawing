"""Routing network: a small network that tells routing.py which edges to reroute and on which side.

routing.route tries 210 waypoints for every edge that crosses another (about 44 % of the edges): slow
(about 0.5 s per graph on an Apple M2 CPU, 3 times the model + refinement). This network looks at each
crossing edge of the drawing and predicts the routing's decision: stay straight, detour on the left or on
the right (left = offsets along the normal (-dy, dx) of source -> target). The search then runs only on
the edges with a detour probability above THRESHOLD, and only on the predicted side.

Input: FEATURES geometric features per edge, computed from the node positions (crossings, how far the
crossed edges stick out on each side, nodes beside the edge, length, degrees...). Model: a 3-layer MLP,
trained on the routing's answers (tools/train_router_net.py). The network only chooses where to search:
the detour itself, and its readability constraints, still come from routing.py.

Only for straight drawings (it was trained on the refined straight drawings of runs/model.pt).
Validation (531 graphs, runs/model.pt + refinement): crossings -8.6 % (full routing: -9.9 %), other
metrics unchanged, about 48 ms per graph instead of about 400 ms.
"""
from pathlib import Path

import torch
import torch.nn as nn

from data.output import Layout
from routing import _crosses, route

FEATURES = 17
THRESHOLD = 0.15  # detour probability above which an edge is searched (lower: more edges, slower, closer to full)
PASSES = 1        # passes of the guided search (a second one brings almost nothing, see routing.PASSES)


def edge_features(pos: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Features (E, FEATURES) of the straight edges of one graph, and the mask (E,) of the edges that cross.

    pos (N, 2) in pixels, edge_index (2, E). Lengths in hundreds of pixels; counts as log(1 + count)."""
    u, v = edge_index
    s, g = pos[u], pos[v]
    ab = g - s
    length = ab.norm(dim=1).clamp_min(1e-6)
    d = ab / length[:, None]
    n = torch.stack((-d[:, 1], d[:, 0]), dim=1)
    E = u.numel()
    index = torch.arange(E, device=pos.device)
    cross = _crosses(s[:, None], g[:, None], s[None], g[None])                    # (E, E) same test as routing
    n_cross = cross.sum(1).float()
    before = (cross & (index[None] < index[:, None])).sum(1).float()              # routing visits edges in order
    # ends of the other edges in the frame of each edge: offset along its normal
    oc = ((s[None] - s[:, None]) * n[:, None]).sum(-1)                            # (E, E)
    od = ((g[None] - s[:, None]) * n[:, None]).sum(-1)
    left = torch.where(cross, torch.maximum(oc, od).clamp_min(0), 0.0).amax(1)    # how far crossed edges stick out
    right = torch.where(cross, (-torch.minimum(oc, od)).clamp_min(0), 0.0).amax(1)
    # fraction along each edge of its crossing points
    k = (oc / torch.where((oc - od).abs() > 1e-9, oc - od, torch.ones_like(oc))).clamp(0, 1)
    x = s[None] + k[..., None] * (g[None] - s[None])
    t = ((x - s[:, None]) * d[:, None]).sum(-1) / length[:, None]
    t_min = torch.where(cross, t, 1.0).amin(1)
    t_max = torch.where(cross, t, 0.0).amax(1)
    # nodes beside the edge: projected inside it, within 100 px, on each side
    on = ((pos[None] - s[:, None]) * n[:, None]).sum(-1)                          # (E, N)
    tn = ((pos[None] - s[:, None]) * d[:, None]).sum(-1) / length[:, None]
    nodes = torch.arange(pos.shape[0], device=pos.device)
    beside = (tn > 0) & (tn < 1) & (nodes[None] != u[:, None]) & (nodes[None] != v[:, None])
    left_nodes = beside & (on > 0) & (on <= 100)
    right_nodes = beside & (on < 0) & (on >= -100)
    left_gap = torch.where(left_nodes, on, 100.0).amin(1)
    right_gap = torch.where(right_nodes, -on, 100.0).amin(1)
    degree = torch.bincount(edge_index.flatten(), minlength=pos.shape[0]).float()
    partners = torch.where(cross, n_cross[None], 0.0).sum(1) / n_cross.clamp_min(1)
    features = torch.stack((
        n_cross.log1p(), before.log1p(), left / 100, right / 100, torch.minimum(left, right) / 100,
        length / 100, t_min, t_max, left_nodes.sum(1).float().log1p(), right_nodes.sum(1).float().log1p(),
        left_gap / 100, right_gap / 100, degree[u].log1p(), degree[v].log1p(), partners.log1p(),
        (left / length).clamp(max=5), (right / length).clamp(max=5)), dim=1)
    return features, n_cross > 0


class RouterNet(nn.Module):
    """MLP: features of an edge -> 3 scores (straight, detour left, detour right). Normalizes its inputs
    with the mean and std of the training features (buffers, saved with the weights)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("std", torch.ones(FEATURES))
        self.mlp = nn.Sequential(nn.Linear(FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.mlp((features - self.mean) / self.std)


def load_router_net(path: Path) -> RouterNet:
    """Network saved by tools/train_router_net.py, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu")
    net = RouterNet(**checkpoint["config"])
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    return net


@torch.no_grad()
def guided_route(layout: Layout, graph, net: RouterNet, threshold: float = THRESHOLD,
                 passes: int = PASSES) -> Layout:
    """Like routing.route, with the search limited to the edges and sides chosen by the network.

    layout: straight drawing (waypoints None or in the middle of their edges). graph can be a PyG batch."""
    pos = layout.positions.detach().cpu()
    edge_index = graph.edge_index.cpu()
    u, v = edge_index
    if layout.waypoints is not None:
        bend = (layout.waypoints.detach().cpu() - ((pos[u] + pos[v]) / 2)[:, None]).norm(dim=-1).amax()
        if bend > 1e-3:
            raise ValueError("guided_route needs a straight drawing (the network was trained on straight edges); "
                             "use routing.route for a drawing with curved edges")
    batch = getattr(graph, "batch", None)
    batch = batch.cpu() if batch is not None else torch.zeros(pos.shape[0], dtype=torch.long)
    edge_graph = batch[u]
    todo = torch.zeros(u.numel(), dtype=torch.bool)
    side = torch.ones(u.numel())
    for b in edge_graph.unique().tolist():
        idx = (edge_graph == b).nonzero(as_tuple=True)[0]
        nodes = (batch == b).nonzero(as_tuple=True)[0]  # PyG numbers the nodes of each graph contiguously
        features, crossing = edge_features(pos[nodes], edge_index[:, idx] - int(nodes[0]))
        p = net(features).softmax(dim=1)
        todo[idx] = crossing & (1 - p[:, 0] > threshold)
        side[idx] = torch.where(p[:, 1] >= p[:, 2], 1.0, -1.0)
    straight = Layout(pos, layout.width, layout.height, None, layout.corner_radius)
    routed = route(straight, graph.cpu() if hasattr(graph, "cpu") else graph, todo=todo, side=side, passes=passes)
    return Layout(layout.positions, layout.width, layout.height,
                  routed.waypoints.to(layout.positions.device), layout.corner_radius)
