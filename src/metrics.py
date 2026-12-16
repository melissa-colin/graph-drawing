"""Differentiable metrics of a drawing, computed in pixels, and the loss (their weighted sum).

Every metric takes a Layout and a GraphInput, or a PyG batch of graphs with the positions of all their
nodes, and returns the mean over the graphs of its value per graph.
The overlaps are computed on the image: each disk or thick edge is drawn with a soft coverage (a sigmoid
of its signed distance function, SDF), and the overlap of two shapes is the sum over the pixels of the
product of their coverages.
"""
import math

import networkx as nx
import torch
from torch_geometric.data import Data
from data import Layout, frame_margin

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


def segments(layout, graph):
    """The edges as segments: their ends a, b (E, 2) (with gradient), the index of each edge (E,), a rank
    (E,, all 0: one piece per edge) and the node at each end (E,), as the edge metrics read them."""
    pos = layout.positions
    u, v = graph.edge_index.to(pos.device)
    edge = torch.arange(u.numel(), device=pos.device)
    return pos[u], pos[v], edge, torch.zeros_like(edge), u, v


def _touching(edge, rank, start, end):
    """(E, E): two edges that touch by construction (their contact is not a defect): the same edge, or a
    common node."""
    same = lambda x, y: (x[:, None] == y[None, :]) & (x[:, None] >= 0)
    node = same(start, start) | same(start, end) | same(end, start) | same(end, end)
    return node | ((edge[:, None] == edge[None, :]) & ((rank[:, None] - rank[None, :]).abs() <= 1))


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
    pu, pv, edge, rank, start, end = segments(layout, graph)
    edge_graph = node_graph_index[graph.edge_index[0].to(pos.device)]
    w = edge_widths(graph, edge_graph, pos)[edge]
    edge_graph = edge_graph[edge]
    with torch.no_grad():
        allowed = torch.triu(~_touching(edge, rank, start, end) & (edge_graph[:, None] == edge_graph[None, :]), diagonal=1)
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
    seg_a, seg_b, edge, _, start, end = segments(layout, graph)
    edge_graph = node_graph_index[graph.edge_index[0].to(pos.device)]
    w = edge_widths(graph, edge_graph, pos)[edge]
    edge_graph = edge_graph[edge]
    with torch.no_grad():
        nodes = torch.arange(pos.shape[0], device=pos.device)
        candidates = (edge_graph[:, None] == node_graph_index[None, :]) & (start[:, None] != nodes) & (end[:, None] != nodes)
        e, k = candidates.nonzero(as_tuple=True)
        keep = _point_segment_distance(pos[k], seg_a[e], seg_b[e]) < r[k] + w[e] / 2 + 2 * MARGIN
        e, k = e[keep], k[keep]
        node_lo, node_hi = pos[k] - (r[k] + MARGIN)[:, None], pos[k] + (r[k] + MARGIN)[:, None]
        edge_lo = torch.minimum(seg_a[e], seg_b[e]) - (w[e] / 2 + MARGIN)[:, None]
        edge_hi = torch.maximum(seg_a[e], seg_b[e]) + (w[e] / 2 + MARGIN)[:, None]
        x0, y0, x1, y1, keep = _boxes(torch.maximum(node_lo, edge_lo), torch.minimum(node_hi, edge_hi), layout.width, layout.height)
    e, k, x0, y0, x1, y1 = (t[keep] for t in (e, k, x0, y0, x1, y1))
    pa, pb, pk, we, rk = seg_a[e], seg_b[e], pos[k], w[e], r[k]
    edge = lambda X, Y, idx: edge_coverage(X, Y, (_col(pa[idx, 0]), _col(pa[idx, 1])), (_col(pb[idx, 0]), _col(pb[idx, 1])), _col(we[idx]))
    disk = lambda X, Y, idx: node_coverage(X, Y, (_col(pk[idx, 0]), _col(pk[idx, 1])), _col(rk[idx]))
    return _overlap(x0, y0, x1, y1, edge, disk, pos) / num_graphs


# ---------------------------------------------------------------------------------------------- crossings, angles

def _side(a, b, p):
    """Signed distance (pixels) from p to the line (a, b)."""
    ab = b - a
    return (ab[:, 0] * (p[:, 1] - a[:, 1]) - ab[:, 1] * (p[:, 0] - a[:, 0])) / ab.norm(dim=1).clamp_min(1e-9)


def _crossing_pairs(layout, graph):
    """Ends a, b (E, 2) of the edges, and the pairs (i, j) of edges of a same graph that cross (edges with a
    common node excluded)."""
    pos = layout.positions
    node_graph_index, _ = node_graph(graph, pos.device)
    a, b, edge, rank, start, end = segments(layout, graph)
    seg_graph = node_graph_index[graph.edge_index[0].to(pos.device)][edge]
    with torch.no_grad():
        i, j = torch.triu((seg_graph[:, None] == seg_graph[None, :]) & ~_touching(edge, rank, start, end), diagonal=1).nonzero(as_tuple=True)
        p, q, r, t = a[i], b[i], a[j], b[j]
        crossing = (_side(p, q, r) * _side(p, q, t) < 0) & (_side(r, t, p) * _side(r, t, q) < 0)
    return a, b, i[crossing], j[crossing]


def edge_crossings(layout, graph):
    """For each pair of crossing edges, the smallest move of one end
    that uncrosses them (its distance to the line of the other one), summed. Its gradient pushes that end
    to the other side."""
    a, b, i, j = _crossing_pairs(layout, graph)
    p, q, r, t = a[i], b[i], a[j], b[j]
    moves = torch.stack((_side(p, q, r).abs(), _side(p, q, t).abs(), _side(r, t, p).abs(), _side(r, t, q).abs()))
    return moves.min(dim=0).values.sum() / node_graph(graph, layout.positions.device)[1]


def count_crossings(layout, graph):
    """Number of crossings (for the evaluation), mean over the graphs of a batch."""
    with torch.no_grad():
        _, _, i, _ = _crossing_pairs(layout, graph)
    return torch.tensor(float(i.numel()), dtype=layout.positions.dtype) / node_graph(graph, layout.positions.device)[1]


def edge_angles(layout, graph):
    """Mean over the nodes of degree >= 2 of 1 - (smallest angle between two of its edges) / (2 pi / degree):
    0 when the edges of every node are evenly spread (minimum angle metric, Purchase 2002)."""
    pos = layout.positions
    n = pos.shape[0]
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    src = torch.cat((u, v))  # each edge from both ends
    degree = torch.bincount(src, minlength=n)
    has_angle = degree >= 2
    vec = pos[torch.cat((v, u))] - pos[src]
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


# ---------------------------------------------------------------------------------------------- screen only
# Metrics defined on the screen only, without the graph distances, to replace the stress. The structure
# comes from forces as in Fruchterman and Reingold ("Graph drawing by force-directed placement", Software:
# Practice and Experience 1991): edges of an ideal length taken from the area of the image (attraction), and
# nodes kept apart (repulsion). The ideal length is sqrt(area / number of nodes), their constant k with C = 1:
# with every node that far from the others, the drawing covers the image.

def ideal_length(layout, graph, node_graph_index, num_graphs, like):
    """Ideal edge length of each graph, in pixels: sqrt(free area of the image / number of nodes)."""
    m = frame_margin(layout.width, layout.height)  # the free area: the image without its border
    nodes = per_graph(torch.ones_like(node_graph_index, dtype=like.dtype), node_graph_index, num_graphs, "sum")
    return torch.sqrt((layout.width - 2 * m) * (layout.height - 2 * m) / nodes)


def edge_lengths(layout, graph):
    """Mean over the edges of (length / ideal length - 1)^2 (attraction, and uniform edge lengths)."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    edge_graph = node_graph_index[u]
    ell = ideal_length(layout, graph, node_graph_index, num_graphs, pos)
    per_edge = ((pos[u] - pos[v]).norm(dim=1) / ell[edge_graph] - 1) ** 2
    count = per_graph(torch.ones_like(per_edge), edge_graph, num_graphs, "sum")
    return (per_graph(per_edge, edge_graph, num_graphs, "sum") / count.clamp_min(1)).mean()


def node_spacing(layout, graph):
    """Pairs of nodes closer than the ideal length: sum of (1 - distance / ideal length)^2, per node
    (repulsion; at short range only, so it does not push the drawing out of the image)."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    ell = ideal_length(layout, graph, node_graph_index, num_graphs, pos)
    i, j = torch.triu(node_graph_index[:, None] == node_graph_index[None, :], diagonal=1).nonzero(as_tuple=True)
    g = node_graph_index[i]
    close = torch.relu(1 - (pos[i] - pos[j]).norm(dim=1) / ell[g]) ** 2
    nodes = per_graph(torch.ones_like(pos[:, 0]), node_graph_index, num_graphs, "sum")
    return (per_graph(close, g, num_graphs, "sum") / nodes).mean()


def space_usage(layout, graph):
    """Our metric: unused part of the width and of the height of the image (without its border), squared,
    summed (0 when the drawing goes from side to side both ways)."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    m = frame_margin(layout.width, layout.height)  # the nodes stay out of the border
    total = pos.new_zeros(())
    for k, size in ((0, layout.width), (1, layout.height)):
        span = per_graph(pos[:, k], node_graph_index, num_graphs, "amax") - per_graph(pos[:, k], node_graph_index, num_graphs, "amin")
        total = total + (torch.relu(1 - span / (size - 2 * m)) ** 2).mean()
    return total


def crossing_angles(layout, graph):
    """For each pair of crossing edges, cos^2 of their angle: 0 at a right angle, 1 when they are almost
    parallel. Larger crossing angles make graphs easier to read (Huang, Eades and Hong, Journal of Visual
    Languages and Computing 2014)."""
    start, end, i, j = _crossing_pairs(layout, graph)
    a, b = end[i] - start[i], end[j] - start[j]
    cos = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-9)
    return (cos ** 2).sum() / node_graph(graph, layout.positions.device)[1]


# ---------------------------------------------------------------------------------------------- shapes
# Simple geometric shapes when they are possible: humans align the nodes and draw edges horizontal,
# vertical or diagonal when they draw graphs by hand (van Ham and Rogowitz, IEEE TVCG 2008), and alignment, collinearity
# and orthogonality make graphs easier to remember (Marriott et al., IEEE TVCG 2012). As soft constraints
# in a force-directed layout, like Kieffer et al. ("Incremental Grid-like Layout Using Soft and Hard
# Constraints", Graph Drawing 2013) and HOLA (Kieffer et al., IEEE TVCG 2016): they only pull what is
# almost in place, the rest is left to the other metrics.

def alignment(layout, graph, reach=8.0):
    """Pairs of nodes almost on the same column (or row), less than reach pixels apart in x (or y):
    sum of (gap / reach)^2, per node, x and y summed. Pairs further apart are left alone."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    i, j = torch.triu(node_graph_index[:, None] == node_graph_index[None, :], diagonal=1).nonzero(as_tuple=True)
    g = node_graph_index[i]
    nodes = per_graph(torch.ones_like(pos[:, 0]), node_graph_index, num_graphs, "sum")
    total = pos.new_zeros(())
    for k in (0, 1):
        gap = (pos[i, k] - pos[j, k]).abs() / reach
        total = total + (per_graph(gap ** 2 * (gap.detach() < 1), g, num_graphs, "sum") / nodes).mean()
    return total


def octilinear(layout, graph):
    """Mean over the edges of sin^2(4 theta): 0 for edges at 0, 45 or 90 degrees (as on a metro map),
    1 half-way between."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    a, b, edge, _, _, _ = segments(layout, graph)
    d = b - a
    square = (d ** 2).sum(dim=1).clamp_min(1e-9)
    sin2 = 2 * d[:, 0] * d[:, 1] / square  # sin(2 theta)
    sin4 = 2 * sin2 * (d[:, 0] ** 2 - d[:, 1] ** 2) / square  # sin(4 theta) = 2 sin(2 theta) cos(2 theta)
    edge_graph = node_graph_index[graph.edge_index[0].to(pos.device)][edge]
    count = per_graph(torch.ones_like(sin4), edge_graph, num_graphs, "sum")
    return (per_graph(sin4 ** 2, edge_graph, num_graphs, "sum") / count.clamp_min(1)).mean()


# ---------------------------------------------------------------------------------------------- symmetry

def symmetry(layout, graph, axes=4):
    """Mirror symmetry: each node reflected about an axis through the center of the drawing should land on
    a node. Mean over the nodes of min_j |R(p_i) - p_j|^2 / l^2, for the best of `axes` axes (0, 45, 90,
    135 degrees). A simple version of the symmetry measure of Welch and Kobourov ("Measuring Symmetry in
    Drawings of Graphs", Computer Graphics Forum 2017), which also matches the edges."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    ell = ideal_length(layout, graph, node_graph_index, num_graphs, pos)
    nodes = per_graph(torch.ones_like(pos[:, 0]), node_graph_index, num_graphs, "sum")
    middle = torch.stack([per_graph(pos[:, k], node_graph_index, num_graphs, "sum") / nodes for k in (0, 1)], dim=1)
    rel = pos - middle[node_graph_index]
    other_graph = node_graph_index[:, None] != node_graph_index[None, :]
    best = None
    for k in range(axes):
        t = 2 * math.pi * k / (2 * axes)  # reflection about the axis of angle t: matrix of angle 2t
        c, s_ = math.cos(2 * t), math.sin(2 * t)
        mirror = torch.stack((c * rel[:, 0] + s_ * rel[:, 1], s_ * rel[:, 0] - c * rel[:, 1]), dim=1)
        d = torch.cdist(mirror, rel).masked_fill(other_graph, float("inf")).min(dim=1).values
        value = per_graph((d / ell[node_graph_index]) ** 2, node_graph_index, num_graphs, "sum") / nodes
        best = value if best is None else torch.minimum(best, value)
    return best.mean()


# ---------------------------------------------------------------------------------------------- the cycle on the oval
# Melissa's drawings: a large cycle around everything, on the oval that fills the screen, the rest inside, as
# in Tutte's drawings (Tutte, "How to Draw a Graph", Proc. London Math. Soc. 1963). For a planar graph the
# cycle is the border of the largest face; otherwise the longest cycle of a cycle basis, grown while adding
# another basis cycle (symmetric difference) still gives one cycle (the longest cycle is hard to find).
_CYCLES = {}  # graph name -> nodes of its largest cycle found, in order


def _outer_cycle(g):
    """The cycle to put around the drawing. For a planar graph, the largest face of a planar embedding (its
    border is a cycle that leaves everything else on one side: drawn inside, nothing crosses it); for the
    others, the largest cycle found. Nodes in order."""
    planar, emb = nx.check_planarity(g)
    if not planar:
        return _largest_cycle(g)
    core = set(nx.k_core(g, 2).nodes())
    seen, best = set(), []
    for u, v in emb.edges():
        if (u, v) in seen:
            continue
        ring = []
        for a in emb.traverse_face(u, v, mark_half_edges=seen):  # the walk, without the trees hanging on it
            if a in core and a not in ring:
                ring.append(a)
        if len(ring) > len(best):
            best = ring
    return best


def _largest_cycle(g):
    def edges(c):
        return {frozenset((c[i], c[(i + 1) % len(c)])) for i in range(len(c))}
    basis = nx.cycle_basis(g)
    if not basis:
        return []
    best = edges(max(basis, key=len))
    grown = True
    while grown:
        grown = False
        for c in basis:
            other = best ^ edges(c)
            if len(other) > len(best):
                h = nx.Graph([tuple(e) for e in other])
                if nx.is_connected(h) and all(d == 2 for _, d in h.degree()):
                    best, grown = other, True
    h = nx.Graph([tuple(e) for e in best])
    return [u for u, _ in nx.find_cycle(h)]  # its nodes in order


def cycle_nodes(graph, device):
    """Nodes of the largest cycle of each graph (M,), in order, and the graph of each one (M,)."""
    index, _ = node_graph(graph, device)
    names = graph.name if isinstance(graph.name, list) else [graph.name]
    index_cpu = index.cpu()
    u, v = graph.edge_index.cpu()
    nodes, owner = [], []
    for k, name in enumerate(names):
        first = int((index_cpu == k).nonzero()[0, 0])
        if name not in _CYCLES:
            mask = index_cpu[u] == k
            g = nx.Graph(zip((u[mask] - first).tolist(), (v[mask] - first).tolist()))
            _CYCLES[name] = _outer_cycle(g)
        nodes += [first + n for n in _CYCLES[name]]
        owner += [k] * len(_CYCLES[name])
    return torch.tensor(nodes, dtype=torch.long, device=device), torch.tensor(owner, dtype=torch.long, device=device)


def _middle(points, index, count):
    """Middle of the box of each group of points (count, 2)."""
    return torch.stack([(per_graph(points[:, k], index, count, "amax") + per_graph(points[:, k], index, count, "amin")) / 2
                        for k in (0, 1)], dim=1)


def _screen(points, width, height):
    """Half of the free frame (2,): in these units the free frame is [-1, 1]^2."""
    return points.new_tensor([width, height]) / 2 - frame_margin(width, height)


def oval_cycle(layout, graph, inside_gap=0.08):
    """Melissa's drawing: a large cycle (_outer_cycle) around everything, on the oval that fills the screen
    (a circle on a square screen), in order and evenly spaced, and the rest of the graph inside (crossings,
    if any, stay inside). In the coordinates where the free frame is [-1, 1]^2, centred on the screen:
    - on the oval: mean of (r - 1)^2 over the nodes of the cycle;
    - in order: consecutive nodes turn the same way by 2 pi / length, mean of (angle - that)^2;
    - inside: the other nodes at r <= 1 - inside_gap, mean of relu(r - (1 - inside_gap))^2.
    Mean over the graphs with a cycle of at least 4 nodes."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    nodes, owner = cycle_nodes(graph, pos.device)
    if nodes.numel() == 0:
        return pos.new_zeros(())
    q = (pos - pos.new_tensor([layout.width / 2, layout.height / 2])) / _screen(pos, layout.width, layout.height)
    r, theta = q.norm(dim=1), torch.atan2(q[:, 1], q[:, 0])
    length = per_graph(torch.ones_like(r[nodes]), owner, num_graphs, "sum")
    on = per_graph((r[nodes] - 1) ** 2, owner, num_graphs, "sum") / length.clamp_min(1)
    following = torch.arange(1, nodes.numel() + 1, device=pos.device)
    last = torch.cat((owner[1:] != owner[:-1], owner.new_ones(1, dtype=torch.bool)))
    start = torch.zeros(num_graphs, dtype=torch.long, device=pos.device).scatter_reduce(
        0, owner, torch.arange(nodes.numel(), device=pos.device), reduce="amin", include_self=False)
    following = torch.where(last, start[owner], following)
    turn = torch.remainder(theta[nodes[following]] - theta[nodes] + math.pi, 2 * math.pi) - math.pi
    way = torch.sign(per_graph(turn.detach(), owner, num_graphs, "sum"))
    order = per_graph((turn - way[owner] * 2 * math.pi / length[owner]) ** 2, owner, num_graphs, "sum") / length.clamp_min(1)
    on_cycle = torch.zeros_like(r, dtype=torch.bool)
    on_cycle[nodes] = True
    count = per_graph((~on_cycle).to(r.dtype), index, num_graphs, "sum")
    inside = per_graph(torch.relu(r - (1 - inside_gap)) ** 2 * ~on_cycle, index, num_graphs, "sum") / count.clamp_min(1)
    has = length >= 4
    return ((on + order + inside) * has).sum() / has.sum().clamp_min(1)


# ---------------------------------------------------------------------------------------------- Melissa's hand drawing
# Rules taken from how Melissa draws a graph by hand: the chains drawn straight (a node with two edges in
# the middle of a straight line), room around the nodes of highest degree, and these placed symmetrically.

def _degree(graph, n, device):
    u, v = graph.edge_index.to(device)
    return torch.bincount(torch.cat((u, v)), minlength=n)


def straight_chains(layout, graph):
    """Nodes with two edges: (1 + cos of the angle between them) / 2, 0 when they make a straight line,
    mean over these nodes."""
    pos = layout.positions
    n = pos.shape[0]
    u, v = graph.edge_index.to(pos.device)
    degree = _degree(graph, n, pos.device)
    middle = degree == 2
    if not middle.any():
        return pos.new_zeros(())
    src, dst = torch.cat((u, v)), torch.cat((v, u))
    keep = middle[src]
    src, dst = src[keep], dst[keep]
    order = src.argsort(stable=True)  # the two edges of each node, one after the other
    src, dst = src[order], dst[order]
    a = pos[dst[0::2]] - pos[src[0::2]]
    b = pos[dst[1::2]] - pos[src[1::2]]
    cos = (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-6)
    return ((1 + cos) / 2).mean()


def _hubs(graph, index, num_graphs, degree, hubs=4):
    """The (at most) `hubs` nodes of highest degree of each graph, degree 3 or more: (nodes, graph of each)."""
    nodes, owner = [], []
    for k in range(num_graphs):
        mine = (index == k).nonzero()[:, 0]
        top = mine[degree[mine].argsort(descending=True)[:hubs]]
        top = top[degree[top] >= 3]
        nodes.append(top)
        owner.append(torch.full_like(top, k))
    return torch.cat(nodes), torch.cat(owner)


def hub_space(layout, graph):
    """Room around the nodes of highest degree (_hubs): a node that is not one of its neighbours, closer than
    R = l sqrt(degree / 3) (l the ideal length, so more room for more edges), costs (1 - distance / R)^2.
    Its own neighbours may stay close (short legs, chains). Mean over the hubs."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    degree = _degree(graph, pos.shape[0], pos.device)
    hubs, owner = _hubs(graph, index, num_graphs, degree)
    if hubs.numel() == 0:
        return pos.new_zeros(())
    ell = ideal_length(layout, graph, index, num_graphs, pos)
    room = ell[owner] * (degree[hubs].to(pos.dtype) / 3).sqrt().clamp_min(1)
    dist = torch.cdist(pos[hubs], pos)
    other = (index[None, :] == owner[:, None]) & (torch.arange(pos.shape[0], device=pos.device)[None, :] != hubs[:, None])
    u, v = graph.edge_index.to(pos.device)
    adjacent = torch.zeros(pos.shape[0], pos.shape[0], dtype=torch.bool, device=pos.device)
    adjacent[u, v] = adjacent[v, u] = True
    other = other & ~adjacent[hubs]
    return ((torch.relu(1 - dist / room[:, None]) ** 2) * other).sum() / hubs.numel()


def hub_symmetry(layout, graph, axes=8):
    """The nodes of highest degree (_hubs) placed symmetrically: their mean at the middle of the drawing, and
    each one mirrored about an axis through the middle (any of `axes` directions, the best one) lands on a
    hub. One hub goes to the middle, two face each other, three make a triangle with one on the axis...
    In ideal lengths, squared, mean over the graphs."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    degree = _degree(graph, pos.shape[0], pos.device)
    hubs, owner = _hubs(graph, index, num_graphs, degree)
    if hubs.numel() == 0:
        return pos.new_zeros(())
    ell = ideal_length(layout, graph, index, num_graphs, pos)
    middle = _middle(pos, index, num_graphs)
    q = (pos[hubs] - middle[owner]) / ell[owner, None]
    count = per_graph(torch.ones_like(q[:, 0]), owner, num_graphs, "sum").clamp_min(1)
    mean = torch.stack([per_graph(q[:, k], owner, num_graphs, "sum") for k in (0, 1)], dim=1) / count[:, None]
    centered = (mean ** 2).sum(dim=1)
    other_graph = owner[:, None] != owner[None, :]
    best = None
    for k in range(axes):
        c, s_ = math.cos(2 * math.pi * k / axes), math.sin(2 * math.pi * k / axes)  # reflection about the axis of angle pi k / axes
        mirror = torch.stack((c * q[:, 0] + s_ * q[:, 1], s_ * q[:, 0] - c * q[:, 1]), dim=1)
        d = torch.cdist(mirror, q).masked_fill(other_graph, float("inf")).min(dim=1).values
        value = per_graph(d ** 2, owner, num_graphs, "sum") / count
        best = value if best is None else torch.minimum(best, value)
    has = per_graph(torch.ones_like(q[:, 0]), owner, num_graphs, "sum") > 0
    return ((centered + best) * has).sum() / has.sum().clamp_min(1)


# ---------------------------------------------------------------------------------------------- without stress: global structure

def _matching(u, v, n):
    """One level of coarsening: edges taken in random order, both ends merged when neither is merged yet
    (greedy matching). Returns the cluster of each node (N,) and the number of clusters."""
    cluster = torch.full((n,), -1, dtype=torch.long)
    next_id = 0
    for e in torch.randperm(u.numel()).tolist():
        a, b = int(u[e]), int(v[e])
        if a != b and cluster[a] < 0 and cluster[b] < 0:
            cluster[a] = cluster[b] = next_id
            next_id += 1
    alone = cluster < 0
    cluster[alone] = torch.arange(next_id, next_id + int(alone.sum()))
    return cluster, next_id + int(alone.sum())


def multilevel(layout, graph, levels=4):
    """The screen forces (edge_lengths, node_spacing) on coarser and coarser versions of the graph: nodes
    merged two by two along edges, a cluster is drawn at the mean of its nodes, and its ideal length grows
    as there are fewer clusters. Gives the drawing its global shape without graph distances, the idea of
    multilevel force-directed layouts (coarsen, place the coarse graph, then refine)."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.cpu()
    cluster_of = torch.arange(pos.shape[0])
    total = pos.new_zeros(())
    for _ in range(levels):
        with torch.no_grad():
            step, count = _matching(u, v, int(cluster_of.max()) + 1)
            cluster_of = step[cluster_of]
            u, v = step[u], step[v]
            keep = u != v
            u, v = u[keep], v[keep]
        index = cluster_of.to(pos.device)
        size = torch.zeros(count, device=pos.device).index_add_(0, index, torch.ones_like(pos[:, 0]))
        centers = torch.zeros(count, 2, device=pos.device, dtype=pos.dtype).index_add_(0, index, pos) / size[:, None]
        cluster_graph = torch.zeros(count, dtype=torch.long, device=pos.device).index_put_((index,), node_graph_index)
        coarse = Layout(centers, layout.width, layout.height)
        coarse_graph = Data(edge_index=torch.stack((u, v)).to(pos.device), batch=cluster_graph, num_graphs=num_graphs,
                            node_size=graph.node_size.to(pos.device).max().expand(count))
        total = total + edge_lengths(coarse, coarse_graph) + node_spacing(coarse, coarse_graph)
    return total / levels


def near_crossings(layout, graph):
    """Pairs of edges (no common node) closer than a margin m = l / 4, l the ideal edge length: sum of
    (1 - d / m)^2, d the distance between the two segments, negative when they cross (minus the smallest
    move that uncrosses them). Unlike edge_crossings, it acts before the edges cross, and keeps edges
    apart, so a tangle can be undone a little at a time."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    start, end, edge, rank, start_node, end_node = segments(layout, graph)
    edge_graph = node_graph_index[graph.edge_index[0].to(pos.device)][edge]
    m = ideal_length(layout, graph, node_graph_index, num_graphs, pos)[edge_graph] / 4
    with torch.no_grad():
        lo, hi = torch.minimum(start, end) - m[:, None], torch.maximum(start, end) + m[:, None]
        boxes = (lo[:, None, :] <= hi[None, :, :]).all(-1) & (lo[None, :, :] <= hi[:, None, :]).all(-1)
        touch = _touching(edge, rank, start_node, end_node)
        i, j = torch.triu((edge_graph[:, None] == edge_graph[None, :]) & ~touch & boxes, diagonal=1).nonzero(as_tuple=True)
    a, b, c, d = start[i], end[i], start[j], end[j]
    sides = torch.stack((_side(a, b, c), _side(a, b, d), _side(c, d, a), _side(c, d, b)))
    crossing = (sides[0] * sides[1] < 0) & (sides[2] * sides[3] < 0)
    apart = torch.stack((_point_segment_distance(c, a, b), _point_segment_distance(d, a, b),
                         _point_segment_distance(a, c, d), _point_segment_distance(b, c, d))).min(dim=0).values
    dist = torch.where(crossing, -sides.abs().min(dim=0).values, apart)
    return (torch.relu(1 - dist / m[i]) ** 2).sum() / num_graphs


def node_edge_gap(layout, graph):
    """Nodes kept away from the edges that do not touch them (Melissa): a node closer than m = l / 4 (l the
    ideal length) to such an edge costs (1 - d / m)^2, d the distance from its centre to the edge. Sum over
    these pairs, mean over the graphs. Unlike edge_node_overlaps, it acts before the edge touches the node."""
    pos = layout.positions
    node_graph_index, num_graphs = node_graph(graph, pos.device)
    start, end, edge, rank, start_node, end_node = segments(layout, graph)
    edge_graph = node_graph_index[graph.edge_index[0].to(pos.device)][edge]
    u, v = graph.edge_index.to(pos.device)
    m = ideal_length(layout, graph, node_graph_index, num_graphs, pos)[edge_graph] / 4
    with torch.no_grad():
        lo, hi = torch.minimum(start, end) - m[:, None], torch.maximum(start, end) + m[:, None]
        near = ((pos[:, None, :] >= lo[None]) & (pos[:, None, :] <= hi[None])).all(-1)  # (N, S): in the box
        mine = node_graph_index[:, None] == edge_graph[None, :]
        nodes = torch.arange(pos.shape[0], device=pos.device)[:, None]
        own = (u[edge][None, :] == nodes) | (v[edge][None, :] == nodes)  # its own edges
        k, s_ = (near & mine & ~own).nonzero(as_tuple=True)
    d = _point_segment_distance(pos[k], start[s_], end[s_])
    return (torch.relu(1 - d / m[s_]) ** 2).sum() / num_graphs


METRICS = {"stress": stress, "scaled_stress": scaled_stress, "node_overlaps": node_overlaps,
           "edge_overlaps": edge_overlaps, "edge_angles": edge_angles, "edge_crossings": edge_crossings,
           "edge_node_overlaps": edge_node_overlaps, "edge_lengths": edge_lengths, "node_spacing": node_spacing,
           "space_usage": space_usage, "crossing_angles": crossing_angles, "multilevel": multilevel,
           "near_crossings": near_crossings, "alignment": alignment, "octilinear": octilinear, "symmetry": symmetry,
           "straight_chains": straight_chains, "hub_space": hub_space, "hub_symmetry": hub_symmetry,
           "oval_cycle": oval_cycle, "node_edge_gap": node_edge_gap}


def loss(layout, graph, weights):
    """Weighted sum of the metrics. weights: {metric name: weight}; missing or 0: not computed."""
    total = layout.positions.new_zeros(())
    for name, metric in METRICS.items():
        if weights.get(name, 0):
            total = total + weights[name] * metric(layout, graph)
    return total
