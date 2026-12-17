"""Draw a graph in an image of any size: the model, then a short refinement that removes the defects left
(crossings, edges over nodes): crossing removal by moving nodes, then a few Adam steps directly on the positions.

    python src/infer.py runs/model.pt graph.graphml out.png --width 1920 --height 1080   (also writes out.json)
"""
import argparse
from pathlib import Path

import torch

from data import Layout, frame_margin, load_graphml, save_png, save_positions
from metrics import _crossing_pairs, ideal_length, loss, node_graph, per_graph
from model import LayoutModel, inside

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)
STEPS = 5    # Adam steps of the refinement, after the crossing removal
# the refinement only uses the terms of the loss that fix local defects: the others (structure, shapes) barely move
# in a few steps, and cost most of the time of a step (3.6 instead of 14.6 ms on a CPU)
LOCAL_TERMS = ("node_overlaps", "edge_node_overlaps", "node_edge_gap", "edge_crossings", "near_crossings")
# nodes kept away from the edges that do not touch them (metrics.node_edge_gap), in the refinement only: 5 times its
# balanced weight. In training it cost a crossing per graph; in the refinement it costs none
NODE_EDGE_GAP = 0.047
# The order and the number of steps were measured on the edge-aware model (3 seeds, 1000 Rome test graphs, 500x500):
# the model alone 22.7 crossings and 29 px of edges over nodes, 23 ms per graph on a CPU; crossing removal then 5 local
# steps 19.9 crossings and 0.9 px, 80 ms; the former refinement (25 steps of the whole loss with crossing removal every
# 8 steps) 19.7 crossings and 0.7 px, 439 ms.


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu")
    config = dict(checkpoint["config"])
    if config.pop("head", "separable") != "separable":  # saved before 15/11/2026
        raise ValueError(f"{path}: old model with the full soft-argmax head, no longer supported")
    config.pop("dropout", None)
    if config.pop("waypoints", 0) or config.pop("curves", None):  # saved before 14/12/2026, or during the curve trials
        raise ValueError(f"{path}: old model with curved edges, no longer supported")
    if config.get("edge_aware", None) not in (None, "aux"):  # trials of 16/12/2026
        raise ValueError(f"{path}: edge-aware model {config['edge_aware']!r}, not kept")
    config["aux_head"] = config.pop("edge_aware", None) == "aux" or config.get("aux_head", False)
    model = LayoutModel(**config)
    model.load_state_dict(checkpoint["state_dict"])
    model.loss_weights = checkpoint["loss_weights"]  # the refinement uses the loss of the end of training
    return model.eval()


UNCROSS_PASSES = 5  # crossing-removal passes, until none helps (at most this many)


def _crosses(p, q, r, s_):
    """Whether the segments [p, q] and [r, s_] cross (broadcast over the leading dimensions)."""
    def side(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    return (side(p, q, r) * side(p, q, s_) < 0) & (side(r, s_, p) * side(r, s_, q) < 0)


def _segment_distance(p, a, b):
    """Distance from the points p to the segments [a, b] (broadcast)."""
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)).clamp(0, 1)
    return (a + t[..., None] * ab - p).norm(dim=-1)


@torch.no_grad()
def uncross(positions, graph, width, height, tries=24, far=24):
    """Crossing removal, an idea of Melissa's (vertex movement, Radermacher et al., "Geometric Heuristics for
    Rectilinear Crossing Minimization", JEA 2019): each node on a crossing edge tries `tries` positions
    near it and near the middle of its neighbours, and `far` anywhere on the screen (a crossing sometimes
    needs a node moved across the drawing), and goes to the one where its edges cross the fewest other
    edges, if that is fewer than now and it stays clear of the other nodes. Straight edges, in place,
    works on a batch."""
    pos = positions
    index, num_graphs = node_graph(graph, pos.device)
    u, v = graph.edge_index.to(pos.device)
    _, _, i, j = _crossing_pairs(Layout(pos, width, height), graph)
    if i.numel() == 0:
        return
    ell = ideal_length(Layout(pos, width, height), graph, index, num_graphs, pos)
    margin = frame_margin(width, height)
    gap = 3 * (graph.node_size.to(pos.device, pos.dtype) if torch.is_tensor(graph.node_size) else pos.new_full((pos.shape[0],), float(graph.node_size)))
    movers = torch.unique(torch.cat((u[i], v[i], u[j], v[j])))
    generator = torch.Generator(device="cpu").manual_seed(0)
    for a in movers[torch.randperm(movers.numel(), generator=generator)].tolist():
        nb = torch.cat((v[u == a], u[v == a]))
        if nb.numel() == 0:
            continue
        g = index[a]
        mine = (index[u] == g) & (u != a) & (v != a)
        eu, ev = u[mine], v[mine]
        touch = (eu[None, :] == nb[:, None]) | (ev[None, :] == nb[:, None])  # (deg, E'): edges sharing the neighbour
        angle = torch.rand(tries, generator=generator).to(pos.device) * 2 * torch.pi
        radius = torch.rand(tries, generator=generator).to(pos.device) * ell[g] * 0.6
        centre = torch.where(torch.arange(tries, device=pos.device)[:, None] % 2 == 0, pos[a], pos[nb].mean(0))
        anywhere = torch.rand(far, 2, generator=generator).to(pos.device) * pos.new_tensor([width - 2 * margin, height - 2 * margin]) + margin
        cand = torch.cat((pos[a][None], centre + radius[:, None] * torch.stack((angle.cos(), angle.sin()), 1), anywhere))
        cand[:, 0].clamp_(margin, width - margin); cand[:, 1].clamp_(margin, height - margin)
        # crossings of the node's edges for each candidate: (C, deg, E')
        cross = _crosses(cand[:, None, None], pos[nb][None, :, None], pos[eu][None, None], pos[ev][None, None]) & ~touch[None]
        count = cross.sum((1, 2))
        others = (index == g) & (torch.arange(pos.shape[0], device=pos.device) != a)
        clear = (torch.cdist(cand, pos[others]) >= gap[others][None]).all(1)
        # and away from the edges: the node from the edges that do not touch it, its edges from the other nodes
        far_edges = (_segment_distance(cand[:, None], pos[eu][None], pos[ev][None]) >= gap[a]).all(1)
        rest = others.clone(); rest[nb] = False
        far_nodes = (_segment_distance(pos[rest][None, None], cand[:, None, None], pos[nb][None, :, None]) >= gap[rest][None, None]).all(2).all(1)
        clear = clear & far_edges & far_nodes
        count = torch.where(clear | (torch.arange(cand.shape[0], device=pos.device) == 0), count, count.new_tensor(10 ** 9))
        best = int(count.argmin())
        if best != 0 and count[best] < count[0]:
            pos[a] = cand[best]


def untangle(layout, graph):
    """Crossing-removal passes (uncross) until none removes a crossing, at most UNCROSS_PASSES. Works on a batch."""
    positions = layout.positions.detach().clone()
    for _ in range(UNCROSS_PASSES):
        before = positions.clone()
        uncross(positions, graph, layout.width, layout.height)
        if torch.equal(before, positions):
            break
    return Layout(positions, layout.width, layout.height)


def refine(layout, graph, weights, steps=STEPS, lr=1.0):
    """Adam steps on the positions (lr: about 1 pixel per step), kept inside the frame. Works on a batch."""
    margin = frame_margin(layout.width, layout.height)
    positions = layout.positions.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([positions], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            loss(Layout(positions, layout.width, layout.height), graph, weights).backward()
            optimizer.step()
            with torch.no_grad():
                positions.copy_(inside(positions, layout.width, layout.height, margin))
    return Layout(positions.detach(), layout.width, layout.height)


def shorten_leaves(layout, graph, ratio=0.35):
    """Leaves (nodes with one edge) moved toward their neighbour, on the same line, to ratio x the ideal
    length (an idea of Melissa's hand drawing). The new edge is a piece of the old one, so it cannot cross
    anything new. A leaf only moves where it stays clear of the other nodes and edges (the next of
    ratio, 0.5, 0.7 that is clear; else it stays). Works on a batch."""
    pos = layout.positions.detach().clone()
    index, num_graphs = node_graph(graph, pos.device)
    ell = ideal_length(layout, graph, index, num_graphs, pos)
    u, v = graph.edge_index.to(pos.device)
    degree = torch.bincount(torch.cat((u, v)), minlength=pos.shape[0])
    radius = graph.node_size.to(pos.device, pos.dtype) if torch.is_tensor(graph.node_size) else torch.full_like(pos[:, 0], float(graph.node_size))
    for e in ((degree[u] == 1) | (degree[v] == 1)).nonzero()[:, 0].tolist():
        leaf, hub = (int(u[e]), int(v[e])) if degree[u[e]] == 1 else (int(v[e]), int(u[e]))
        direction = pos[leaf] - pos[hub]
        length = float(direction.norm())
        same = (index == index[leaf]).nonzero()[:, 0]
        mine = (index[u] == index[leaf]) & (u != leaf) & (v != leaf)
        for r in (ratio, 0.5, 0.7):
            target = float(ell[index[leaf]]) * r
            if target >= length:
                break
            p = pos[hub] + direction * (target / length)
            others = same[(same != leaf) & (same != hub)]
            near_node = (pos[others] - p).norm(dim=1) < 3 * radius[others] + radius[leaf]
            a, b = pos[u[mine]], pos[v[mine]]
            t = (((p - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1).clamp_min(1e-9)).clamp(0, 1)
            near_edge = (a + t[:, None] * (b - a) - p).norm(dim=1) < 2 * radius[leaf]
            if not near_node.any() and not near_edge.any():
                pos[leaf] = p
                break
    return Layout(pos, layout.width, layout.height)


def center(layout, graph):
    """Moves each drawing to the middle of the image: on a wide screen, a drawing that keeps its shape only
    fills the height, and the model leaves the free space on one side."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    shift = torch.stack([(size - per_graph(pos[:, k], index, num_graphs, "amax") - per_graph(pos[:, k], index, num_graphs, "amin")) / 2
                         for k, size in ((0, layout.width), (1, layout.height))], dim=1)
    return Layout(pos + shift[index], layout.width, layout.height)


def draw(model, graph, rounds=ROUNDS, steps=STEPS, width=None, height=None):
    """The model, then the refinement (crossing removal, then `steps` Adam steps on the local defect terms), then
    the leaves shortened. A single graph is refined on the CPU: its tensors are tiny, and on a GPU launching
    hundreds of small operations per step costs more than computing them."""
    with torch.no_grad():
        layout = model(graph, rounds, width, height)
    if steps <= 0:
        return center(layout, graph)
    weights = {k: v for k, v in {**model.loss_weights, "node_edge_gap": NODE_EDGE_GAP}.items() if k in LOCAL_TERMS}
    if getattr(graph, "batch", None) is None:
        device = layout.positions.device
        refined = refine(untangle(layout.to("cpu"), graph.cpu()), graph.cpu(), weights, steps)
        return center(shorten_leaves(refined, graph.cpu()).to(device), graph)
    refined = refine(untangle(layout, graph), graph, weights, steps)
    return center(shorten_leaves(refined, graph), graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a graph with a trained model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("graphml", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--steps", type=int, default=STEPS, help="refinement steps (0: model only)")
    parser.add_argument("--width", type=int, default=500)
    parser.add_argument("--height", type=int, default=500)
    args = parser.parse_args()
    graph = load_graphml(args.graphml)
    layout = draw(load_model(args.model), graph, args.rounds, args.steps, args.width, args.height)
    save_png(layout, graph, args.out_png)
    save_positions(layout, graph, args.out_png.with_suffix(".json"))
