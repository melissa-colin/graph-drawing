"""Differentiable metrics of a drawing, computed in pixels, and the loss (their weighted sum).

Every metric takes a Layout and a GraphInput, or a PyG batch of graphs with the positions of all their
nodes, and returns the mean over the graphs of its value per graph.
The overlaps are computed on the image: each disk or thick edge is drawn with a soft coverage (a sigmoid
of its signed distance function, SDF), and the overlap of two shapes is the sum over the pixels of the
product of their coverages.
"""
import math

import torch
from torch_geometric.utils import to_undirected

SOFTNESS = 0.5  # width of the soft border of the shapes, in pixels
MARGIN = SOFTNESS * math.log(99)  # beyond this distance outside a shape, its coverage is below 1 %


def node_graph(graph, device):
    """Graph of each node (N,) and number of graphs (all zeros and 1 for a single graph)."""
    batch = getattr(graph, "batch", None)
    if batch is None:
        return torch.zeros(graph.num_nodes, dtype=torch.long, device=device), 1
    return batch.to(device), int(graph.num_graphs)


def per_graph(values, graph_index, num_graphs, reduce):
    """Reduce values to one per graph: reduce = "sum", "amin" or "amax"."""
    return values.new_zeros(num_graphs).scatter_reduce(0, graph_index, values, reduce=reduce, include_self=False)


def edge_widths(graph, edge_graph, like):
    """Width of each edge: edge_width is a float for one graph, a (B,) tensor in a batch."""
    width = graph.edge_width
    if torch.is_tensor(width) and width.dim() > 0:
        return width.to(device=like.device, dtype=like.dtype)[edge_graph]
    return like.new_full(edge_graph.shape, float(width))


# ---------------------------------------------------------------------------------------------- stress

def stress(layout, graph):
    """Kamada-Kawai stress in pixels: sum over the pairs of (|p_u - p_v| - L d_uv)^2 / (L d_uv)^2.
    d_uv counts edges; L (pixels per edge) is chosen so that the ideal drawing fills the image: the two
    farthest nodes go from one side to the other, minus the node radius on each side."""
    pos = layout.positions
    i, j = graph.dist_index.to(pos.device)
    d = graph.dist_value.to(device=pos.device, dtype=pos.dtype)
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    pair_graph = node_graph_index[i]
    radius = per_graph(graph.node_size.to(device=pos.device, dtype=pos.dtype), node_graph_index, num_graphs, "amax")
    L = (min(layout.width, layout.height) - 2 * radius) / per_graph(d, pair_graph, num_graphs, "amax").clamp_min(1)
    d_px = L[pair_graph] * d
    e = (pos[i] - pos[j]).norm(dim=1)
    return ((e - d_px) ** 2 / d_px ** 2).sum() / num_graphs


def scaled_stress(layout, graph):
    """Stress at the best scale (scale-normalized stress, Ahmed et al. 2026, what CoRe-GD trains on):
    sum of (s |p_u - p_v| - d_uv)^2 / d_uv^2 with the scale s that minimizes it (closed form). Shape only."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    i, j = graph.dist_index.to(pos.device)
    d = graph.dist_value.to(device=pos.device, dtype=pos.dtype)
    pair_graph, w = node_graph_index[i], d ** -2
    e = (pos[i] - pos[j]).norm(dim=1)
    s = per_graph(w * e * d, pair_graph, num_graphs, "sum") / per_graph(w * e * e, pair_graph, num_graphs, "sum").clamp_min(1e-12)
    return (w * (s[pair_graph] * e - d) ** 2).sum() / num_graphs


# ---------------------------------------------------------------------------------------------- overlaps

def node_coverage(X, Y, c, r):
    """Soft coverage in [0, 1] of the disk (center c, radius r) at the pixel centers (X, Y)."""
    return torch.sigmoid(-(torch.sqrt((X - c[0]).square() + (Y - c[1]).square() + 1e-12) - r) / SOFTNESS)


def edge_coverage(X, Y, a, b, w):
    """Soft coverage of the edge [a, b] (rectangle of width w, flat ends) at the pixel centers (X, Y)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = torch.sqrt(dx.square() + dy.square() + 1e-12)
    ux, uy = dx / length, dy / length
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    along = ((X - mx) * ux + (Y - my) * uy).abs() - length / 2  # > 0 beyond an end
    across = (-(X - mx) * uy + (Y - my) * ux).abs() - w / 2  # > 0 beside the edge
    outside = torch.sqrt(along.clamp(min=0).square() + across.clamp(min=0).square() + 1e-12)
    inside = torch.minimum(torch.maximum(along, across), along.new_zeros(()))
    return torch.sigmoid(-(outside + inside) / SOFTNESS)


def _col(t):
    return t[:, None, None]


def _boxes(lo, hi, W, H):
    """Pixel box of each pair, cut to the image: x0 <= X < x1, y0 <= Y < y1, and whether it is not empty."""
    x0, y0 = lo[:, 0].floor().clamp(min=0), lo[:, 1].floor().clamp(min=0)
    x1, y1 = (hi[:, 0].ceil() + 1).clamp(max=W), (hi[:, 1].ceil() + 1).clamp(max=H)
    return x0, y0, x1, y1, (x0 < x1) & (y0 < y1)


def _overlap(x0, y0, x1, y1, coverage_i, coverage_j, like, max_cells=2_000_000):
    """Sum over the pairs and the pixels of their box of coverage_i * coverage_j.
    All the pairs at once, in chunks of at most max_cells pixels (pairs sorted by box size)."""
    total = like.new_zeros(())
    if x0.numel() == 0:
        return total
    sx, sy = x1 - x0, y1 - y0
    order = torch.argsort(sx * sy)
    sxs, sys_ = sx[order].long().tolist(), sy[order].long().tolist()
    start = 0
    while start < len(sxs):
        end, mx, my = start + 1, sxs[start], sys_[start]
        while end < len(sxs) and (end - start + 1) * max(mx, sxs[end]) * max(my, sys_[end]) <= max_cells:
            mx, my, end = max(mx, sxs[end]), max(my, sys_[end]), end + 1
        idx = order[start:end]
        X = (_col(x0[idx]) + torch.arange(mx, dtype=like.dtype, device=like.device)[None, None, :]).expand(-1, my, -1)
        Y = (_col(y0[idx]) + torch.arange(my, dtype=like.dtype, device=like.device)[None, :, None]).expand(-1, -1, mx)
        inside = (X < _col(x1[idx])) & (Y < _col(y1[idx]))  # the chunk is as big as its largest box
        total = total + (coverage_i(X, Y, idx) * coverage_j(X, Y, idx) * inside).sum()
        start = end
    return total


def node_overlaps(layout, graph):
    """Area (pixels) where two disks overlap."""
    pos = layout.positions
    r = graph.node_size.to(device=pos.device, dtype=pos.dtype)
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    with torch.no_grad():  # which pairs and which pixels: no gradient
        same_graph = torch.triu(node_graph_index[:, None] == node_graph_index[None, :], diagonal=1)
        close = (torch.cdist(pos, pos) < r[:, None] + r[None, :] + 2 * MARGIN) & same_graph
        i, j = close.nonzero(as_tuple=True)
        lo = torch.maximum(pos[i] - r[i, None], pos[j] - r[j, None]) - MARGIN
        hi = torch.minimum(pos[i] + r[i, None], pos[j] + r[j, None]) + MARGIN
        x0, y0, x1, y1, keep = _boxes(lo, hi, layout.width, layout.height)
    i, j, x0, y0, x1, y1 = (t[keep] for t in (i, j, x0, y0, x1, y1))
    pi, pj, ri, rj = pos[i], pos[j], r[i], r[j]
    disk = lambda p, rad: lambda X, Y, idx: node_coverage(X, Y, (_col(p[idx, 0]), _col(p[idx, 1])), _col(rad[idx]))
    return _overlap(x0, y0, x1, y1, disk(pi, ri), disk(pj, rj), pos) / num_graphs


def _share_node(u, v):
    """(E, E): the two edges have an end in common."""
    return (u[:, None] == u[None, :]) | (u[:, None] == v[None, :]) | (v[:, None] == u[None, :]) | (v[:, None] == v[None, :])


def _clip_to_strip(p0, p1, a, b, half_width):
    """Part of the segment [p0, p1] at most half_width from the line (a, b): its ends and whether it exists."""
    ab = b - a
    normal = torch.stack((-ab[:, 1], ab[:, 0]), dim=1) / ab.norm(dim=1, keepdim=True).clamp_min(1e-12)
    s0, ds = ((p0 - a) * normal).sum(1), ((p1 - p0) * normal).sum(1)
    parallel = ds.abs() < 1e-9
    safe = torch.where(parallel, torch.ones_like(ds), ds)
    t1, t2 = (-half_width - s0) / safe, (half_width - s0) / safe
    lo = torch.where(parallel, torch.zeros_like(ds), torch.minimum(t1, t2)).clamp(min=0)
    hi = torch.where(parallel, torch.ones_like(ds), torch.maximum(t1, t2)).clamp(max=1)
    nonempty = (lo <= hi) & (~parallel | (s0.abs() <= half_width))
    return p0 + lo[:, None] * (p1 - p0), p0 + hi[:, None] * (p1 - p0), nonempty


def edge_overlaps(layout, graph):
    """Area (pixels) where two thick edges without a common node overlap."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    edge_graph = node_graph_index[u]
    w = edge_widths(graph, edge_graph, pos)
    pu, pv = pos[u], pos[v]
    with torch.no_grad():
        allowed = torch.triu(~_share_node(u, v) & (edge_graph[:, None] == edge_graph[None, :]), diagonal=1)
        box_min, box_max = torch.minimum(pu, pv) - w[:, None] / 2, torch.maximum(pu, pv) + w[:, None] / 2
        touch = ((box_min[:, None] - 2 * MARGIN < box_max[None, :]) & (box_min[None, :] - 2 * MARGIN < box_max[:, None])).all(dim=-1)
        i, j = (touch & allowed).nonzero(as_tuple=True)
        # tight box: only the part of each edge close to the other one can be covered by both
        # (for two crossing edges, a few pixels around the crossing instead of their whole bounding boxes)
        rho_i, rho_j = w[i] / 2 + MARGIN, w[j] / 2 + MARGIN
        ai, bi, ok_i = _clip_to_strip(pu[i], pv[i], pu[j], pv[j], rho_i + rho_j)
        aj, bj, ok_j = _clip_to_strip(pu[j], pv[j], pu[i], pv[i], rho_i + rho_j)
        lo = torch.maximum(torch.minimum(ai, bi) - rho_i[:, None], torch.minimum(aj, bj) - rho_j[:, None])
        hi = torch.minimum(torch.maximum(ai, bi) + rho_i[:, None], torch.maximum(aj, bj) + rho_j[:, None])
        x0, y0, x1, y1, keep = _boxes(lo, hi, layout.width, layout.height)
        keep = keep & ok_i & ok_j
    i, j, x0, y0, x1, y1 = (t[keep] for t in (i, j, x0, y0, x1, y1))
    edge = lambda a, b, width: lambda X, Y, idx: edge_coverage(
        X, Y, (_col(a[idx, 0]), _col(a[idx, 1])), (_col(b[idx, 0]), _col(b[idx, 1])), _col(width[idx]))
    return _overlap(x0, y0, x1, y1, edge(pu[i], pv[i], w[i]), edge(pu[j], pv[j], w[j]), pos) / num_graphs


def _point_segment_distance(p, a, b):
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0, 1)
    return (p - (a + t[:, None] * ab)).norm(dim=-1)


def edge_node_overlaps(layout, graph, clearance=0.0):
    """Area (pixels) where an edge covers a node it does not touch (it looks connected to it).
    clearance: wanted empty space around the nodes, in pixels (the nodes are grown by that much)."""
    pos = layout.positions
    r = graph.node_size.to(device=pos.device, dtype=pos.dtype) + clearance
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    edge_graph = node_graph_index[u]
    w = edge_widths(graph, edge_graph, pos)
    with torch.no_grad():
        nodes = torch.arange(pos.shape[0], device=pos.device)
        candidates = (edge_graph[:, None] == node_graph_index[None, :]) & (u[:, None] != nodes) & (v[:, None] != nodes)
        e, k = candidates.nonzero(as_tuple=True)
        keep = _point_segment_distance(pos[k], pos[u[e]], pos[v[e]]) < r[k] + w[e] / 2 + 2 * MARGIN
        e, k = e[keep], k[keep]
        node_lo, node_hi = pos[k] - (r[k] + MARGIN)[:, None], pos[k] + (r[k] + MARGIN)[:, None]
        edge_lo = torch.minimum(pos[u[e]], pos[v[e]]) - (w[e] / 2 + MARGIN)[:, None]
        edge_hi = torch.maximum(pos[u[e]], pos[v[e]]) + (w[e] / 2 + MARGIN)[:, None]
        x0, y0, x1, y1, keep = _boxes(torch.maximum(node_lo, edge_lo), torch.minimum(node_hi, edge_hi), layout.width, layout.height)
    e, k, x0, y0, x1, y1 = (t[keep] for t in (e, k, x0, y0, x1, y1))
    pa, pb, pk, we, rk = pos[u[e]], pos[v[e]], pos[k], w[e], r[k]
    edge = lambda X, Y, idx: edge_coverage(X, Y, (_col(pa[idx, 0]), _col(pa[idx, 1])), (_col(pb[idx, 0]), _col(pb[idx, 1])), _col(we[idx]))
    disk = lambda X, Y, idx: node_coverage(X, Y, (_col(pk[idx, 0]), _col(pk[idx, 1])), _col(rk[idx]))
    return _overlap(x0, y0, x1, y1, edge, disk, pos) / num_graphs


# ---------------------------------------------------------------------------------------------- crossings, angles

def _side(a, b, p):
    """Signed distance (pixels) from p to the line (a, b)."""
    ab = b - a
    return (ab[:, 0] * (p[:, 1] - a[:, 1]) - ab[:, 1] * (p[:, 0] - a[:, 0])) / ab.norm(dim=1).clamp_min(1e-9)


def _crossing_pairs(pos, graph):
    """Edges (u, v) and the pairs (i, j) of edges of a same graph, without a common node, that cross."""
    node_graph_index, _ = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    edge_graph = node_graph_index[u]
    with torch.no_grad():
        i, j = torch.triu((edge_graph[:, None] == edge_graph[None, :]) & ~_share_node(u, v), diagonal=1).nonzero(as_tuple=True)
        a, b, c, d = pos[u[i]], pos[v[i]], pos[u[j]], pos[v[j]]
        crossing = (_side(a, b, c) * _side(a, b, d) < 0) & (_side(c, d, a) * _side(c, d, b) < 0)
    return u, v, i[crossing], j[crossing]


def edge_crossings(layout, graph):
    """For each pair of crossing edges, the smallest move of one end that uncrosses them (its distance to
    the line of the other edge), summed. Its gradient pushes that end to the other side."""
    pos = layout.positions
    u, v, i, j = _crossing_pairs(pos, graph)
    a, b, c, d = pos[u[i]], pos[v[i]], pos[u[j]], pos[v[j]]
    moves = torch.stack((_side(a, b, c).abs(), _side(a, b, d).abs(), _side(c, d, a).abs(), _side(c, d, b).abs()))
    return moves.min(dim=0).values.sum() / node_graph(graph, pos.device)[1]


def count_crossings(layout, graph):
    """Number of pairs of crossing edges (for the evaluation), mean over the graphs of a batch."""
    pos = layout.positions.detach()
    _, _, i, _ = _crossing_pairs(pos, graph)
    return torch.tensor(float(i.numel()), dtype=pos.dtype) / node_graph(graph, pos.device)[1]


def edge_angles(layout, graph):
    """Mean over the nodes of degree >= 2 of 1 - (smallest angle between two of its edges) / (2 pi / degree):
    0 when the edges of every node are evenly spread (minimum angle metric, Purchase 2002)."""
    pos = layout.positions
    n = pos.shape[0]
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    src, dst = to_undirected(graph.edge_index, num_nodes=graph.num_nodes).to(pos.device)  # each edge from both ends
    degree = torch.bincount(src, minlength=n)
    has_angle = degree >= 2
    vec = pos[dst] - pos[src]
    valid = vec.detach().norm(dim=1) > 1e-6  # a zero-length edge has no direction
    vec = torch.where(valid[:, None], vec, vec.new_tensor([1.0, 0.0]))
    angle = torch.atan2(vec[:, 1], vec[:, 0])
    # sort the edges by node, then by direction: the angles between neighbor edges are the gaps
    order = torch.argsort(angle.detach())
    order = order[torch.argsort(src[order], stable=True)]
    node, angle = src[order], angle[order]
    first = torch.cumsum(degree, 0) - degree
    rank = torch.arange(node.numel(), device=pos.device)
    is_last = rank == first[node] + degree[node] - 1  # the last edge of a node wraps to its first one
    gap = angle[torch.where(is_last, first[node], rank + 1)] - angle + is_last.to(pos.dtype) * 2 * math.pi
    theta_min = pos.new_full((n,), 2 * math.pi).scatter_reduce(0, node, gap, reduce="amin", include_self=False)
    per_node = torch.where(has_angle, 1.0 - theta_min / (2 * math.pi / degree.clamp(min=1).to(pos.dtype)), torch.zeros_like(theta_min))
    count = per_graph(has_angle.to(pos.dtype), node_graph_index, num_graphs, "sum")
    return (per_graph(per_node, node_graph_index, num_graphs, "sum") / count.clamp_min(1)).mean()


METRICS = {"stress": stress, "scaled_stress": scaled_stress, "node_overlaps": node_overlaps,
           "edge_overlaps": edge_overlaps, "edge_angles": edge_angles, "edge_crossings": edge_crossings,
           "edge_node_overlaps": edge_node_overlaps}


def loss(layout, graph, weights):
    """Weighted sum of the metrics. weights: {metric name: weight}; missing or 0: not computed."""
    total = layout.positions.new_zeros(())
    for name, metric in METRICS.items():
        if weights.get(name, 0):
            total = total + weights[name] * metric(layout, graph)
    return total
