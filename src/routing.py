"""Edge routing after refinement: move the waypoint of edges that cross others, to remove crossings.

The gradient of the losses cannot remove a crossing with a curve: the crossing cost pushes the waypoint
across the other edge, which only moves the crossing to the other segment of the same edge. Removing it
needs a long detour around an end of the other edge, along which the loss does not decrease. This step
searches for those detours directly, without gradient: nodes fixed, for each edge that has crossings, a
grid of waypoint positions (fraction along the edge x offset along its normal) is tried, and the one with
the fewest crossings is kept, if it has strictly fewer than the current route and stays readable:
- at least NODE_CLEAR px from every node the edge does not touch (node radius 4 + margin of the
  edge_node_overlaps coverage: at 4.5 px the detours raised that metric);
- at least EDGE_CLEAR px from every edge it neither crosses nor shares a node with (no running along an edge;
  crossing either segment of a bent edge counts as crossing that edge);
- its waypoint at least WAYPOINT_CLEAR px from every other edge, shared nodes included;
- at most MAX_STRETCH times the straight length, an angle of at least MIN_ANGLE degrees at the waypoint
  (no hairpin), and the waypoint inside the frame.
Ties: the shortest route. PASSES passes over the edges (a detour can free another edge).

Validation (531 graphs, model.pt + refinement, straight edges): crossings -9.9 %, edge overlaps -7.2 %,
edges over nodes -8.9 %, edges close to nodes -6.4 %; stress, angles and node overlaps unchanged;
3.5 % of the edges rerouted; about 0.5 s per graph on an Apple M2 CPU.

One waypoint per edge only: a straight layout gets one (in the middle, unchanged unless rerouted).

Guided search (router_net.py): `todo` limits the search to some edges and `side` to one side of each
(+1: offsets along the normal (-dy, dx), -1: the other side), PASSES can be lowered with `passes`.
"""
import torch

from data.output import Layout

FRACTIONS = torch.linspace(0.1, 0.9, 10)   # candidate positions along the edge (same range as min_gap 0.1)
OFFSETS = torch.linspace(-100.0, 100.0, 21)  # candidate offsets along the normal, in pixels
PASSES = 2
NODE_CLEAR = 6.0      # px from the nodes the edge does not touch
EDGE_CLEAR = 4.0      # px from the edges it neither crosses nor shares a node with
WAYPOINT_CLEAR = 8.0  # px from the waypoint to every other edge
MAX_STRETCH = 1.5     # route length / straight length
MIN_ANGLE = 60.0      # degrees, angle of the edge at its waypoint (180 = straight)


def _side(a, b, p):
    ab = b - a
    return ab[..., 0] * (p[..., 1] - a[..., 1]) - ab[..., 1] * (p[..., 0] - a[..., 0])


def _crosses(a, b, c, d):
    """Strict crossing of the segments [a, b] and [c, d] (broadcast shapes (..., 2)): same test as
    metrics.edge_crossings (segments sharing an endpoint never cross)."""
    return (_side(a, b, c) * _side(a, b, d) < 0) & (_side(c, d, a) * _side(c, d, b) < 0)


def _distance(a, b, p):
    """Distance from the points p to the segments [a, b] (broadcast shapes (..., 2))."""
    ab = b - a
    t = (((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp_min(1e-9)).clamp(0, 1)
    return (p - (a + t[..., None] * ab)).norm(dim=-1)


def _route_graph(pos, u, v, waypoints, width, height, margin, todo=None, side=None, passes=PASSES):
    """Reroute the edges (u, v) of one graph: pos (N, 2), waypoints (E, 2), changed in place.
    todo: (E,) bool, edges to search (None: all); side: (E,) +1 / -1, side of the offsets (None: both)."""
    E = u.numel()
    if E < 2:
        return waypoints
    ab = pos[v] - pos[u]
    length = ab.norm(dim=1)
    normal = torch.stack((-ab[:, 1], ab[:, 0]), dim=1) / length[:, None].clamp_min(1e-9)
    t, o = torch.meshgrid(FRACTIONS.to(pos), OFFSETS.to(pos), indexing="ij")
    t, o = t.flatten(), o.flatten()
    nodes = torch.arange(pos.shape[0], device=pos.device)
    min_cos = torch.cos(torch.deg2rad(torch.tensor(MIN_ANGLE))).item()
    edges = torch.arange(E, device=pos.device)

    candidates = todo.nonzero(as_tuple=True)[0].tolist() if todo is not None else range(E)
    for _ in range(passes):
        changed = False
        for e in candidates:
            others = edges != e
            # the 2 segments of every other edge: source -> waypoint, then waypoint -> target
            A = torch.cat((pos[u[others]], waypoints[others]))
            B = torch.cat((waypoints[others], pos[v[others]]))
            s, g = pos[u[e]], pos[v[e]]
            current = waypoints[e]
            if not (_crosses(s, current, A, B).any() or _crosses(current, g, A, B).any()):
                continue  # no crossing: nothing to gain
            if length[e] < 1e-6:
                continue

            te, oe = (t, o) if side is None else (t[o * side[e] > 0], o[o * side[e] > 0])
            cand = torch.cat((current[None], s + te[:, None] * ab[e] + oe[:, None] * normal[e]))  # (C, 2)
            first = _crosses(s, cand[:, None], A[None], B[None])        # (C, Y)
            second = _crosses(cand[:, None], g, A[None], B[None])
            n_cross = first.sum(1) + second.sum(1)

            far = pos[(nodes != u[e]) & (nodes != v[e])][None]           # (1, M, 2)
            ok = ((_distance(s, cand[:, None], far).amin(1) >= NODE_CLEAR)
                  & (_distance(cand[:, None], g, far).amin(1) >= NODE_CLEAR))
            ok &= (cand[:, 0] >= margin) & (cand[:, 0] <= width - margin)
            ok &= (cand[:, 1] >= margin) & (cand[:, 1] <= height - margin)
            route_length = (cand - s).norm(dim=1) + (g - cand).norm(dim=1)
            ok &= route_length <= MAX_STRETCH * length[e] + 1e-6
            to_s, to_g = s - cand, g - cand
            cos = (to_s * to_g).sum(1) / (to_s.norm(dim=1) * to_g.norm(dim=1)).clamp_min(1e-9)
            ok &= cos <= min_cos
            ok &= _distance(A[:, None], B[:, None], cand[None]).amin(0) >= WAYPOINT_CLEAR
            # no running along another edge: each segment of the route vs each other segment that it
            # neither crosses nor shares a node with (other segments touch a node only at their own end)
            start = torch.cat((u[others], torch.full_like(u[others], -1)))
            end = torch.cat((torch.full_like(v[others], -1), v[others]))
            n = int(others.sum())
            for a, b, node, crossing in ((s, cand[:, None], u[e], first), (cand[:, None], g, v[e], second)):
                # crossing either segment of an edge = crossing that edge: a route crossing an edge next to
                # its waypoint passes close to its other segment, which must not count as running along it
                crossing = (crossing[:, :n] | crossing[:, n:]).repeat(1, 2)
                shares = (start == node) | (end == node)
                gap = torch.minimum(torch.minimum(_distance(a, b, A[None]), _distance(a, b, B[None])),
                                    torch.minimum(_distance(A[None], B[None], a), _distance(A[None], B[None], b)))
                ok &= ~((gap < EDGE_CLEAR) & ~crossing & ~shares[None]).any(1)
            ok[0] = True  # the current route stays allowed

            score = torch.where(ok, n_cross.to(pos) * 1e6 + route_length, torch.full_like(route_length, float("inf")))
            best = int(score.argmin())
            if best != 0 and n_cross[best] < n_cross[0]:
                waypoints[e] = cand[best]
                changed = True
        if not changed:
            break
    return waypoints


@torch.no_grad()
def route(layout: Layout, graph, margin: float = 4.0, todo: torch.Tensor | None = None,
          side: torch.Tensor | None = None, passes: int = PASSES) -> Layout:
    """Layout with one waypoint per edge (E, 1, 2), rerouted to remove crossings (see the module docstring).

    layout: straight (waypoints None: one waypoint is added in the middle of each edge) or with one waypoint
    per edge. graph can be a PyG batch: each graph is routed on its own.
    todo (E,) bool, side (E,) +1 / -1, passes: guided search (see the module docstring), all edges by default."""
    pos = layout.positions.detach()
    u, v = graph.edge_index.to(pos.device)
    if layout.waypoints is None:
        waypoints = (pos[u] + pos[v]) / 2
    elif layout.waypoints.shape[1] == 1:
        waypoints = layout.waypoints.detach()[:, 0].clone()
    else:
        raise NotImplementedError(f"routing handles 1 waypoint per edge, got {layout.waypoints.shape[1]}")

    batch = getattr(graph, "batch", None)
    if batch is None:
        _route_graph(pos, u, v, waypoints, layout.width, layout.height, margin, todo, side, passes)
    else:
        edge_graph = batch.to(pos.device)[u]
        for b in range(int(graph.num_graphs)):
            idx = (edge_graph == b).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            nodes = (batch.to(pos.device) == b).nonzero(as_tuple=True)[0]
            offset = int(nodes[0])  # PyG batches number the nodes of each graph contiguously
            local = waypoints[idx]
            _route_graph(pos[nodes], u[idx] - offset, v[idx] - offset, local, layout.width, layout.height, margin,
                         None if todo is None else todo[idx], None if side is None else side[idx], passes)
            waypoints[idx] = local
    return Layout(layout.positions, layout.width, layout.height, waypoints[:, None], layout.corner_radius)
