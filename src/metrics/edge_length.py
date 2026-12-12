import torch

from data.input import GraphInput
from data.output import Layout
from metrics.batching import cached, node_graph, path_points, per_graph


def edge_length(layout: Layout, graph: GraphInput, min_chord: float = 1.0) -> torch.Tensor:
    """Excess length of the curved edges, as a loss: mean over the edges of length(path) / chord - 1.

    path: the polyline source -> waypoints -> target (see path_points); chord: the straight segment
    source -> target. 0 for a straight edge, grows with the detour. Without it, bending an edge costs
    nothing, and the model bends them as soon as any other metric gains a little (edge_angles first).
    Only the excess counts, not the length itself: the stress already sets the distance between the nodes.

    The chord in the denominator is detached: the metric pulls the waypoints back toward the segment,
    and does not push the nodes apart to make a detour relatively smaller. It is clamped to min_chord
    pixels: two nodes almost on top of each other would make the ratio explode (node_overlaps already
    keeps them apart).
    Without waypoints (straight edges): 0.
    graph can be a PyG batch: mean over the edges of each graph, then mean over the graphs.
    """
    pos = layout.positions
    if layout.waypoints is None or layout.waypoints.shape[1] == 0:
        return pos.sum() * 0.0  # 0 linked to pos: backward always works

    node_graph_index, num_graphs = node_graph(graph, pos.device)

    def static():  # depends on the graph only: cached while refining one graph
        u, v = graph.edge_index.to(pos.device)
        edge_graph = node_graph_index[u]
        count = per_graph(torch.ones_like(u, dtype=pos.dtype), edge_graph, num_graphs, "sum")
        return u, v, edge_graph, count
    u, v, edge_graph, count = cached(graph, ("edge_length", str(pos.device)), static)

    path = path_points(pos, layout.waypoints, u, v)                          # (E, K + 2, 2)
    length = (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(dim=1)            # (E,) polyline length
    chord = (pos[v] - pos[u]).norm(dim=1)                                    # (E,) straight length
    excess = (length - chord) / chord.detach().clamp_min(min_chord)          # >= 0 (triangle inequality)

    # mean over the edges of each graph (0 for a graph without edges), then over the graphs
    total = per_graph(excess, edge_graph, num_graphs, "sum")
    return (total / count.clamp_min(1)).mean()
