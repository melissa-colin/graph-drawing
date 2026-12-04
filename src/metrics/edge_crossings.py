import torch

from data.input import GraphInput
from data.output import Layout
from metrics.batching import cached, node_graph


def _side(a, b, p):
    """Signed distance (pixels) from p to the line (a, b): > 0 on one side, < 0 on the other.
    Works on any shape (..., 2), broadcasting included."""
    ab = b - a
    cross = ab[..., 0] * (p[..., 1] - a[..., 1]) - ab[..., 1] * (p[..., 0] - a[..., 0])
    return cross / ab.norm(dim=-1).clamp_min(1e-9)


def _candidate_pairs(graph, device):
    """Pairs (i, j), i < j, of edges of the same graph. With waypoints, two edges sharing a node can cross
    elsewhere along their paths, so (unlike straight edges) they are not excluded.
    Static (depends on the graph only), cached while refining one graph."""
    def compute():
        u, v = graph.edge_index.to(device)
        node_graph_index, _ = node_graph(graph, device)
        edge_graph = node_graph_index[u]
        same_graph = edge_graph[:, None] == edge_graph[None, :]
        i, j = torch.triu(same_graph, diagonal=1).nonzero(as_tuple=True)
        return u, v, i, j
    return cached(graph, ("crossing_edge_pairs", str(device)), compute)


def _path_points(pos, waypoints, u, v):
    """(E, K + 2, 2): source, K waypoints, target of each edge. K = 0 without waypoints (straight edges)."""
    source, target = pos[u][:, None], pos[v][:, None]
    if waypoints is None:
        return torch.cat((source, target), dim=1)
    return torch.cat((source, waypoints, target), dim=1)



def _crossing_segments(path, i, j):
    """Find intersections between every pair of segments belonging to different edges."""
    start, end = path[:, :-1], path[:, 1:]

    a, b = start[i][:, :, None], end[i][:, :, None]
    c, d = start[j][:, None], end[j][:, None]

    # Signed distances to the supporting lines
    sab_c = _side(a, b, c)
    sab_d = _side(a, b, d)
    scd_a = _side(c, d, a)
    scd_b = _side(c, d, b)

    # Proper intersections in the interior of both segments
    crossing = ( (sab_c * sab_d < 0)& (scd_a * scd_b < 0))

    p, s, t = crossing.nonzero(as_tuple=True)
    return i[p], j[p], s, t



def edge_crossings(layout: Layout, graph: GraphInput) -> torch.Tensor:
    """(ta docstring d'origine, plus ce paragraphe à la place de « Pairs sharing a node are ignored. »)

    With layout.waypoints (E, K, 2), each edge is the polyline source -> waypoints -> target, and every
    pair of segments of two different edges is tested. The endpoints of a segment can be waypoints, so the
    gradient also moves them. The polyline is used without rounding (corner_radius is ignored): an
    approximation that is exact away from the corners. Crossings of an edge with itself are not counted.
    graph can be a PyG batch: sum per graph, mean over the graphs.
    """
    pos = layout.positions
    _, num_graphs = node_graph(graph, pos.device)
    u, v, i, j = _candidate_pairs(graph, pos.device)

    path = _path_points(pos, layout.waypoints, u, v)
    start, end = path[:, :-1], path[:, 1:]
    with torch.no_grad():  # which pairs cross: geometry only, no gradient
        ei, ej, s, t = _crossing_segments(path, i, j)

    a, b, c, d = start[ei, s], end[ei, s], start[ej, t], end[ej, t]  # with gradient
    moves = torch.stack((_side(a, b, c).abs(), _side(a, b, d).abs(), _side(c, d, a).abs(), _side(c, d, b).abs()))
    return moves.min(dim=0).values.sum() / num_graphs + pos.sum() * 0.0  # + 0 linked to pos: backward always works


def count_crossings(layout: Layout, graph: GraphInput) -> torch.Tensor:
    """Number of crossings between segments of different edges (not differentiable: for evaluation).
    Batch: mean over the graphs. Without waypoints, the number of crossing pairs of edges, as before."""
    pos = layout.positions.detach()
    waypoints = None if layout.waypoints is None else layout.waypoints.detach()
    u, v = graph.edge_index.to(pos.device)
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    edge_graph = node_graph_index[u]
    same_graph = edge_graph[:, None] == edge_graph[None, :]
    i, j = torch.triu(same_graph, diagonal=1).nonzero(as_tuple=True)
    path = _path_points(pos, waypoints, u, v)
    ei, _, _, _ = _crossing_segments(path, i, j)
    return pos.new_tensor(float(ei.numel())) / num_graphs