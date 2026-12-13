import torch

from data.input import GraphInput
from data.output import Layout
from metrics.batching import cached, node_graph, path_points


def _side(a, b, p):
    """Signed distance (pixels) from p to the line (a, b): > 0 on one side, < 0 on the other.
    Works on any shape (..., 2), broadcasting included."""
    ab = b - a
    cross = ab[..., 0] * (p[..., 1] - a[..., 1]) - ab[..., 1] * (p[..., 0] - a[..., 0])
    return cross / ab.norm(dim=-1).clamp_min(1e-9)


def _crosses(a, b, c, d):
    """Proper crossing of the segments [a, b] and [c, d] (any shapes (..., 2), broadcasting included):
    each segment has the two ends of the other strictly on both sides of its line, so segments that
    only touch (a shared node or waypoint) never cross. Also used by the routing (routing/search.py)."""
    return (_side(a, b, c) * _side(a, b, d) < 0) & (_side(c, d, a) * _side(c, d, b) < 0)


def _candidate_pairs(graph, device):
    """Pairs (i, j), i <= j, of edges of the same graph. With waypoints, two edges sharing a node can cross
    elsewhere along their paths, so (unlike straight edges) they are not excluded, and an edge can cross
    itself: (i, i) is kept too. Static (depends on the graph only), cached while refining one graph."""
    def compute():
        u, v = graph.edge_index.to(device)
        node_graph_index, _ = node_graph(graph, device)
        edge_graph = node_graph_index[u]
        same_graph = edge_graph[:, None] == edge_graph[None, :]
        i, j = torch.triu(same_graph, diagonal=0).nonzero(as_tuple=True)
        return u, v, i, j
    return cached(graph, ("crossing_edge_pairs", str(device)), compute)


def _crossing_segments(path, i, j):
    """Proper crossings (s, t) between segment s of edge i and segment t of edge j, for each pair (i, j).
    When i == j (self-crossing), only s < t - 1: each pair of segments once, and two consecutive segments
    share a waypoint, which is not a crossing."""
    start, end = path[:, :-1], path[:, 1:]
    n_seg = start.shape[1]

    a, b = start[i][:, :, None], end[i][:, :, None]
    c, d = start[j][:, None], end[j][:, None]

    # Proper intersections in the interior of both segments
    crossing = _crosses(a, b, c, d)

    # same edge: keep segments s < t - 1 only
    seg = torch.arange(n_seg, device=path.device)
    far_apart = seg[None, :] > seg[:, None] + 1  # (n_seg, n_seg): t > s + 1
    crossing = crossing & ((i != j)[:, None, None] | far_apart)

    p, s, t = crossing.nonzero(as_tuple=True)
    return i[p], j[p], s, t


def edge_crossings(layout: Layout, graph: GraphInput) -> torch.Tensor:
    """Edge crossings, as a loss: sum over the crossing pairs of segments of the smallest move that uncrosses them.

    Two segments [a, b] and [c, d] cross when c and d are on both sides of the line (a, b) AND a and b
    on both sides of the line (c, d). Moving one endpoint across the other line is enough to uncross them
    (both endpoints then lie on the same side). The cost of a crossing pair is the smallest of these moves:
        min(|d(c)|, |d(d)|, |d(a)|, |d(b)|)   (perpendicular distances, in pixels)
    0 when no edges cross, and its gradient pushes the closest endpoint to the other side: unlike
    edge_overlaps (overlap area of the thick edges), it does uncross the edges.

    With layout.waypoints (E, K, 2), each edge is the polyline source -> waypoints -> target, and every
    pair of segments is tested: of two different edges, or two non-consecutive segments of the same edge
    (self-crossing). The endpoints of a segment can be waypoints, so the gradient also moves them. The
    polyline is used without rounding (corner_radius is ignored): an approximation that is exact away
    from the corners. Segments sharing an endpoint (a common node, or a waypoint) never count: the test
    is strict. graph can be a PyG batch: sum per graph, mean over the graphs.
    """
    pos = layout.positions
    _, num_graphs = node_graph(graph, pos.device)
    u, v, i, j = _candidate_pairs(graph, pos.device)

    path = path_points(pos, layout.waypoints, u, v)
    start, end = path[:, :-1], path[:, 1:]
    with torch.no_grad():  # which pairs cross: geometry only, no gradient
        ei, ej, s, t = _crossing_segments(path, i, j)

    a, b, c, d = start[ei, s], end[ei, s], start[ej, t], end[ej, t]  # with gradient
    moves = torch.stack((_side(a, b, c).abs(), _side(a, b, d).abs(), _side(c, d, a).abs(), _side(c, d, b).abs()))
    return moves.min(dim=0).values.sum() / num_graphs + pos.sum() * 0.0  # + 0 linked to pos: backward always works


def count_crossings(layout: Layout, graph: GraphInput) -> torch.Tensor:
    """Number of crossings between segments, self-crossings included (not differentiable: for evaluation).
    Batch: mean over the graphs. Without waypoints, the number of crossing pairs of edges, as before."""
    pos = layout.positions.detach()
    waypoints = None if layout.waypoints is None else layout.waypoints.detach()
    _, num_graphs = node_graph(graph, pos.device)
    u, v, i, j = _candidate_pairs(graph, pos.device)
    path = path_points(pos, waypoints, u, v)
    ei, _, _, _ = _crossing_segments(path, i, j)
    return pos.new_tensor(float(ei.numel())) / num_graphs
