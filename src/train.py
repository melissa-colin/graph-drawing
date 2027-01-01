"""Training in three steps. From the project root: python src/train.py SEED

Data: the Rome training split + 30 000 Rome-like graphs (data/synth30k.pt, made by benchmark/gen_synth.py), a random
screen for each batch, early stopping on the Rome validation split. The best model of each step is saved after
every epoch that improves it: runs/model_SEED_1.pt, runs/model_SEED_2.pt, runs/model_SEED_3.pt (the final one).
1. Structure: screen forces only (PHASE_1_WEIGHTS).
2. Readability: the other metrics, each balanced on the step-1 drawings, the rules of our hand drawings (RULES) and
   the crossings (CROSSINGS) reinforced, with the auxiliary head of the model.
3. Distillation: the model also learns its own drawings refined (crossing removal, then a few Adam steps).
"""
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation

import networkx as nx
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from data import Layout, flip_pe_signs, frame_margin, graph_input, load_dataset, redraw_noise, split_dataset
from metrics import METRICS, _crossing_pairs, ideal_length, loss, node_graph
from model import LayoutModel, inside

PHASE_1_WEIGHTS = {"edge_lengths": 1, "node_spacing": 1, "space_usage": 1, "multilevel": 1}
PHASE_2_METRICS = ["node_overlaps", "edge_overlaps", "edge_angles", "edge_crossings", "edge_node_overlaps",
                   "crossing_angles", "near_crossings", "alignment", "octilinear", "symmetry"]
RULES = {"straight_chains": 5, "hub_space": 5, "hub_symmetry": 5, "oval_cycle": 5}  # our hand drawings, x5
CROSSINGS = {"edge_crossings": 5, "near_crossings": 5, "edge_node_overlaps": 5, "edge_lengths": 2}
AUX_WEIGHT = 0.1  # weight of the auxiliary loss
DISTILL = 5  # weight of the distance to the refined drawing (step 3)
UNCROSS_PASSES = 5
STEPS = 5  # Adam steps of the refinement
LOCAL_TERMS = ("node_overlaps", "edge_node_overlaps", "node_edge_gap", "edge_crossings", "near_crossings")
NODE_EDGE_GAP = 0.047
BATCH = 16
# validation screens, always the same for the same batches so that the epochs compare
VAL_SIZES = [(100, 100), (200, 200), (320, 240), (500, 500), (640, 480), (800, 600), (1024, 768), (1280, 720),
             (1366, 768), (1920, 1080), (2560, 1440), (3840, 2160), (390, 844), (1080, 1920)]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def screen(nodes):
    """A random screen (width 100 to 3840 px, ratio 0.45 to 2.2); its smallest side is at least 100 px, more for
    a graph of more than 50 nodes."""
    low = max(100, round(100 * math.sqrt(nodes / 50)))
    width = math.exp(random.uniform(math.log(low), math.log(3840)))
    ratio = math.exp(random.uniform(math.log(0.45), math.log(2.2)))
    return max(low, round(width)), max(low, min(2160 * 2, round(width / ratio)))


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
    """Crossing removal (vertex movement): each node on a crossing edge tries `tries` positions near it or near
    its neighbours and `far` anywhere on the screen, and moves to the one where its edges cross the fewest other
    edges, if that is fewer than now and it stays clear of the other nodes and edges. In place, on a batch."""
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
        touch = (eu[None, :] == nb[:, None]) | (ev[None, :] == nb[:, None])  # edges sharing the neighbour
        angle = torch.rand(tries, generator=generator).to(pos.device) * 2 * torch.pi
        radius = torch.rand(tries, generator=generator).to(pos.device) * ell[g] * 0.6
        centre = torch.where(torch.arange(tries, device=pos.device)[:, None] % 2 == 0, pos[a], pos[nb].mean(0))
        anywhere = torch.rand(far, 2, generator=generator).to(pos.device) * pos.new_tensor([width - 2 * margin, height - 2 * margin]) + margin
        cand = torch.cat((pos[a][None], centre + radius[:, None] * torch.stack((angle.cos(), angle.sin()), 1), anywhere))
        cand[:, 0].clamp_(margin, width - margin); cand[:, 1].clamp_(margin, height - margin)
        cross = _crosses(cand[:, None, None], pos[nb][None, :, None], pos[eu][None, None], pos[ev][None, None]) & ~touch[None]
        count = cross.sum((1, 2))
        others = (index == g) & (torch.arange(pos.shape[0], device=pos.device) != a)
        clear = (torch.cdist(cand, pos[others]) >= gap[others][None]).all(1)
        far_edges = (_segment_distance(cand[:, None], pos[eu][None], pos[ev][None]) >= gap[a]).all(1)
        rest = others.clone(); rest[nb] = False
        far_nodes = (_segment_distance(pos[rest][None, None], cand[:, None, None], pos[nb][None, :, None]) >= gap[rest][None, None]).all(2).all(1)
        clear = clear & far_edges & far_nodes
        count = torch.where(clear | (torch.arange(cand.shape[0], device=pos.device) == 0), count, count.new_tensor(10 ** 9))
        best = int(count.argmin())
        if best != 0 and count[best] < count[0]:
            pos[a] = cand[best]


def untangle(layout, graph):
    """Crossing-removal passes (uncross) until none removes a crossing, at most UNCROSS_PASSES."""
    positions = layout.positions.detach().clone()
    for _ in range(UNCROSS_PASSES):
        before = positions.clone()
        uncross(positions, graph, layout.width, layout.height)
        if torch.equal(before, positions):
            break
    return Layout(positions, layout.width, layout.height)


def refine(layout, graph, weights, steps=STEPS, lr=1.0):
    """Adam steps on the positions (about 1 pixel per step), kept inside the frame."""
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


def distill_loss(layout, batch, weights):
    """Mean over the nodes of (distance to the refined drawing / ideal edge length)^2."""
    with torch.no_grad():
        local = {k: v for k, v in {**weights, "node_edge_gap": NODE_EDGE_GAP}.items() if k in LOCAL_TERMS}
        target = refine(untangle(layout, batch), batch, local, STEPS).positions
    index, num_graphs = node_graph(batch, layout.positions.device)
    ell = ideal_length(layout, batch, index, num_graphs, layout.positions)[index]
    return (((layout.positions - target).norm(dim=1) / ell) ** 2).mean()


def batch_loss(model, batch, weights, size, augment=False, iterations=None, distill=0.0):
    """Mean loss over the graphs of the batch."""
    batch = batch.to(DEVICE)
    if augment:
        batch = flip_pe_signs(redraw_noise(batch))
    layout = model(batch, iterations, *size)
    total = loss(layout, batch, weights)
    if model.aux_head is not None:
        total = total + AUX_WEIGHT * model.aux_loss(layout, batch)
    if distill:
        total = total + distill * distill_loss(layout, batch, weights)
    return total


def train_step(model, batch, weights, optimizer, distill=0.0):
    """One step, with a random number of rounds and gradient clipping, as in CoRe-GD."""
    iterations = max(round(random.gauss(model.iterations, 1.0)), 1)
    largest = int(torch.bincount(batch.batch).max())
    optimizer.zero_grad()
    value = batch_loss(model, batch, weights, screen(largest), augment=True, iterations=iterations, distill=distill)
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()
    return value.item()


@torch.no_grad()
def validation_loss(model, graphs, weights, distill=0.0):
    model.eval()
    total = sum(float(batch_loss(model, b, weights, VAL_SIZES[k % len(VAL_SIZES)], distill=distill)) * b.num_graphs
                for k, b in enumerate(DataLoader(graphs, batch_size=32)))
    model.train()
    return total / len(graphs)


@torch.no_grad()
def balanced_weights(model, graphs, base_weights, names, share=0.1):
    """Each metric of names weighs share (10 %) of the step-1 loss, on average over the step-1 drawings of the
    validation graphs (the balancing of DeepGD's Adaptive Weight)."""
    model.eval()
    sums = dict.fromkeys(["base"] + names, 0.0)
    for k, b in enumerate(DataLoader(graphs, batch_size=32)):
        b = b.to(DEVICE)
        layout = model(b, None, *VAL_SIZES[k % len(VAL_SIZES)])
        sums["base"] += float(loss(layout, b, base_weights))
        for name in names:
            sums[name] += float(METRICS[name](layout, b))
    model.train()
    weights = dict(base_weights)
    for name in names:
        weights[name] = round(share * sums["base"] / max(sums[name], 1e-4 * sums["base"]), 6)
    print("step 2 weights:", weights, flush=True)
    return weights


def save(model, weights, path):
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": model.config,
                "loss_weights": weights}, path)


def train(model, graphs, val_graphs, weights, epochs, lr, patience, path, distill=0.0):
    """Adam with early stopping; the best model is saved to path after every epoch that improves it, and kept."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad = float("inf"), 0
    for epoch in range(1, epochs + 1):
        loader = DataLoader(graphs, batch_size=BATCH, shuffle=True)
        losses = [train_step(model, b, weights, optimizer, distill)
                  for b in tqdm(loader, desc=f"{path.name} {epoch}/{epochs}", mininterval=60)]
        val = validation_loss(model, val_graphs, weights, distill)
        print(f"{path.name} epoch {epoch}: train {sum(losses) / len(losses):.4f}, val {val:.4f}", flush=True)
        if val < best:
            best, bad = val, 0
            save(model, weights, path)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])


def strip(g):
    """Without the graph distances: the loss does not use them, and all the graphs of a batch must match."""
    for key in ("dist_index", "dist_value"):
        if key in g:
            del g[key]
    return g


def load_data(data=Path("data/rome"), synth=Path("data/synth30k.pt")):
    """Training graphs (Rome training split + synthetic graphs) and validation graphs (Rome)."""
    rome = load_dataset(data)
    train_files, val_files, _ = split_dataset(data)
    graphs = [strip(rome[p.stem]) for p in train_files]
    for k, (n, edges) in enumerate(torch.load(synth)):
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
        graphs.append(graph_input(G, f"synth{k}", distances=False))
    return graphs, [strip(rome[p.stem]) for p in val_files]


def main(seed, runs=Path("runs")):
    graphs, val_graphs = load_data()
    print(len(graphs), "training graphs", flush=True)
    random.seed(seed); torch.manual_seed(seed)
    runs.mkdir(exist_ok=True)
    p1, p2, p3 = (runs / f"model_{seed}_{k}.pt" for k in (1, 2, 3))

    model = LayoutModel(graphs[0].x.shape[1], hidden=64, width=500, height=500).to(DEVICE)
    train(model, graphs, val_graphs, PHASE_1_WEIGHTS, 40, 2e-4, 4, p1)

    weights = balanced_weights(model, val_graphs, PHASE_1_WEIGHTS, PHASE_2_METRICS + list(RULES))
    for name, factor in {**RULES, **CROSSINGS}.items():
        weights[name] *= factor
    step1 = model
    model = LayoutModel(**{**step1.config, "aux_head": True})
    model.load_state_dict(step1.state_dict(), strict=False)  # the auxiliary head starts from scratch
    model = model.to(DEVICE).train()
    train(model, graphs, val_graphs, weights, 12, 1e-4, 3, p2)
    train(model, graphs, val_graphs, weights, 3, 1e-4, 3, p3, distill=DISTILL)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
