"""Draw a graph in an image of any size: the model, then the edges taken off the nodes they graze, then the
leaves shortened, then the drawing centred and enlarged to the frame.

    python src/infer.py runs/model.pt graph.graphml out.png --width 1920 --height 1080   (also writes out.json)
"""
import argparse
from pathlib import Path

import torch

from data import Layout, frame_margin, load_graphml, save_png, save_positions
from metrics import MARGIN, edge_widths, ideal_length, node_graph, per_graph
from model import LayoutModel, inside

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu")
    model = LayoutModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.loss_weights = checkpoint["loss_weights"]
    return model.eval()


def _crosses(p, q, r, s_):
    """Whether the segments [p, q] and [r, s_] cross (broadcast over the leading dimensions)."""
    def side(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    return (side(p, q, r) * side(p, q, s_) < 0) & (side(r, s_, p) * side(r, s_, q) < 0)


@torch.no_grad()
def unstick(layout, graph, margin=MARGIN, passes=3):
    """Edges taken off the nodes they graze (the model places its nodes a few pixels off: an edge goes 2 to 4 px
    into a node it does not touch, about 4 times per Rome graph). Each such node is pushed away from the edge,
    perpendicularly, to its radius + half the edge width + margin (the soft border of the shapes in the
    metrics), unless that adds a crossing to its edges or brings it against another node. Works on a batch."""
    pos = layout.positions.detach().clone()
    u, v = graph.edge_index.to(pos.device)
    index, _ = node_graph(graph, pos.device)
    r = graph.node_size.to(pos.device, pos.dtype) if torch.is_tensor(graph.node_size) else torch.full_like(pos[:, 0], float(graph.node_size))
    w = edge_widths(graph, index[u], pos)
    frame = frame_margin(layout.width, layout.height)
    nodes = torch.arange(pos.shape[0], device=pos.device)
    for _ in range(passes):
        a, b = pos[u], pos[v]
        t = (((pos[:, None] - a[None]) * (b - a)[None]).sum(-1) / ((b - a) ** 2).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
        d = (a[None] + t[..., None] * (b - a)[None] - pos[:, None]).norm(dim=-1)  # (N, E): node to edge
        close = (d < r[:, None] + w[None] / 2 + margin) & (u[None] != nodes[:, None]) & (v[None] != nodes[:, None]) \
            & (index[:, None] == index[u][None])
        moved = False
        for k, e in close.nonzero().tolist():
            A, B, p = pos[u[e]], pos[v[e]], pos[k]
            q = A + ((p - A) * (B - A)).sum().div((B - A).pow(2).sum().clamp_min(1e-9)).clamp(0, 1) * (B - A)
            need = r[k] + w[e] / 2 + margin
            if (p - q).norm() >= need:  # already pushed away by an earlier move
                continue
            n = p - q if (p - q).norm() > 1e-6 else torch.stack((A[1] - B[1], B[0] - A[0]))
            cand = inside(q + n / n.norm() * need, layout.width, layout.height, frame)
            nb = torch.cat((v[u == k], u[v == k]))  # its neighbours: its edges are [k, nb]
            mine = (index[u] == index[k]) & (u != k) & (v != k)
            eu, ev = u[mine], v[mine]
            touch = (eu[None] == nb[:, None]) | (ev[None] == nb[:, None])  # edges sharing a neighbour cannot cross

            def crossings(x):
                return int((_crosses(x, pos[nb][:, None], pos[eu][None], pos[ev][None]) & ~touch).sum())
            others = (index == index[k]) & (nodes != k)
            if crossings(cand) > crossings(p) or ((pos[others] - cand).norm(dim=1) < r[others] + r[k] + margin).any():
                continue
            pos[k] = cand
            moved = True
        if not moved:
            break
    return Layout(pos, layout.width, layout.height)


def shorten_leaves(layout, graph, ratio=0.7):
    """Leaves (nodes with one edge) moved toward their neighbour, on the same line, to ratio x the ideal
    length (an idea of Melissa's hand drawing; 0.7 rather than 0.35 keeps the edge lengths more even and the nodes
    further apart, for 0.2 more crossing per Rome graph). The new edge is a piece of the old one, so it cannot cross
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


def fill(layout, graph):
    """Each centred drawing enlarged by one factor (its shape kept) until it touches the frame: the shortened leaves
    and the model leave it smaller than the screen (about 68 % of the screen used instead of 79 % on Rome). A uniform
    scale changes no crossing and no ratio of lengths or angles, and only moves nodes and edges apart."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    m = frame_margin(layout.width, layout.height)
    middle = pos.new_tensor([layout.width / 2, layout.height / 2])
    factor = torch.stack([(size / 2 - m) / (torch.maximum(per_graph(pos[:, k], index, num_graphs, "amax") - size / 2,
                                                             size / 2 - per_graph(pos[:, k], index, num_graphs, "amin"))).clamp_min(1e-9)
                          for k, size in ((0, layout.width), (1, layout.height))], dim=1).amin(dim=1).clamp_min(1.0)
    return Layout(middle + (pos - middle) * factor[index, None], layout.width, layout.height)


def draw(model, graph, rounds=ROUNDS, width=None, height=None):
    """The model, then the edges taken off the nodes, the leaves shortened, the drawing centred and enlarged to the
    frame. A single graph is done on the CPU: its tensors are tiny, and on a GPU launching many small operations
    costs more."""
    with torch.no_grad():
        layout = model(graph, rounds, width, height)
    if getattr(graph, "batch", None) is None:
        device = layout.positions.device
        layout, graph = layout.to("cpu"), graph.cpu()
        return fill(center(shorten_leaves(unstick(layout, graph), graph), graph), graph).to(device)
    return fill(center(shorten_leaves(unstick(layout, graph), graph), graph), graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a graph with a trained model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("graphml", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--width", type=int, default=500)
    parser.add_argument("--height", type=int, default=500)
    args = parser.parse_args()
    graph = load_graphml(args.graphml)
    layout = draw(load_model(args.model), graph, args.rounds, args.width, args.height)
    save_png(layout, graph, args.out_png)
    save_positions(layout, graph, args.out_png.with_suffix(".json"))
