"""Training, in three phases, without the stress. Run from the project root: python src/train.py
(Rome graphs in data/rome). Every image size is seen in training (SIZES, one at random per batch).

1. The structure: screen forces only (edge_lengths, node_spacing, space_usage) and the same forces on
   coarser and coarser versions of the graph (multilevel), which give the global shape.
2. A fine-tuning adds the screen metrics, each at 10 % of the phase-1 loss (balanced on the phase-1
   drawings, DeepGD's Adaptive Weight), and the rules taken from our hand drawings (RULES), balanced the
   same way then multiplied by their factor.
3. The model learns its own refined drawings: at every step, the target is its drawing refined (crossing
   removal, then a few Adam steps on the local defects), and the distance to it is added to the loss.
Without multilevel, the screen metrics alone fold the drawings (about 38 crossings per Rome test graph
against 24 with the stress); with it, about 25, without any graph distance.
"""
import copy
import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation

import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from data import flip_pe_signs, load_dataset, redraw_noise, split_dataset
from data import Layout, frame_margin
from infer import _crosses
from metrics import METRICS, _crossing_pairs, ideal_length, loss, node_graph
from model import LayoutModel, inside

PHASE_1_WEIGHTS = {"edge_lengths": 1, "node_spacing": 1, "space_usage": 1, "multilevel": 1}
PHASE_2_METRICS = ["node_overlaps", "edge_overlaps", "edge_angles", "edge_crossings", "edge_node_overlaps",
                   "crossing_angles", "near_crossings", "alignment", "octilinear", "symmetry"]
# rules of our hand drawings (metrics.py), with their factor: straight chains, room and symmetry around the
# big nodes, the outer cycle on the screen's oval (3 seeds each, 1000 Rome test graphs: 24.4 -> 23.5 crossings)
RULES = {"straight_chains": 5, "hub_space": 5, "hub_symmetry": 5, "oval_cycle": 5}
# the crossing terms rewarded 5 times more, with the auxiliary head of the model (model.aux_head): the head tells
# the model where its edges cross, this tells it to care (3 seeds, without refinement: 23.7 -> 22.7 crossings)
CROSSINGS = {"edge_crossings": 5, "near_crossings": 5, "edge_node_overlaps": 5}
AUX_WEIGHT = 0.1  # weight of the auxiliary loss
# phase 3: weight of the distance to the refined drawing, in ideal edge lengths squared (about 30 % of the loss), and
# its epochs (3 seeds, 1000 Rome test graphs: 22.7 -> 20.6 crossings)
DISTILL = 5
DISTILL_RETOUCH = False  # True: the target also gets the retouches of the drawing (infer.draw), so the model learns them
DISTILL_EPOCHS = 4
# the refinement that phase 3 imitates: crossing removal (uncross), then a few Adam steps on the terms of the loss
# that fix local defects, with nodes kept away from the edges that do not touch them (metrics.node_edge_gap)
UNCROSS_PASSES = 5
STEPS = 5
LOCAL_TERMS = ("node_overlaps", "edge_node_overlaps", "node_edge_gap", "edge_crossings", "near_crossings")
NODE_EDGE_GAP = 0.047
# image sizes (width, height) seen in training, one drawn at random per batch: common screens and windows,
# from a small square to a 4K screen, landscape and portrait (phones). One model for every size by drawing
# the size at random during training, as FlexiViT (Beyer et al., "FlexiViT: One Model for All Patch Sizes",
# CVPR 2023, arXiv:2212.08013) does for the patch size and NaViT (Dehghani et al., "Patch n' Pack: NaViT, a
# Vision Transformer for any Aspect Ratio and Resolution", NeurIPS 2023, arXiv:2307.06304) for the resolution.
SEED = 0  # random seed of the training runs
SIZES = [(100, 100), (200, 200), (320, 240), (500, 500), (640, 480), (800, 600), (1024, 768), (1280, 720),
         (1366, 768), (1920, 1080), (2560, 1440), (3840, 2160), (390, 844), (1080, 1920)]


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


def distill_loss(layout, batch, weights):
    """Mean over the nodes of (distance to the refined drawing / ideal edge length)^2; the refined drawing is
    the drawing itself refined (untangle, then refine, then the retouches if DISTILL_RETOUCH), without gradient."""
    with torch.no_grad():
        local = {k: v for k, v in {**weights, "node_edge_gap": NODE_EDGE_GAP}.items() if k in LOCAL_TERMS}
        target = refine(untangle(layout, batch), batch, local, STEPS)
        if DISTILL_RETOUCH:
            from infer import center, fill, shorten_leaves, unstick
            target = fill(center(shorten_leaves(unstick(target, batch), batch), batch), batch)
        target = target.positions
    index, num_graphs = node_graph(batch, layout.positions.device)
    ell = ideal_length(layout, batch, index, num_graphs, layout.positions)[index]
    return (((layout.positions - target).norm(dim=1) / ell) ** 2).mean()


def batch_loss(model, batch, weights, augment=False, iterations=None, size=(500, 500), distill=0.0):
    """Mean loss over the graphs of the batch (the model and the metrics take the whole batch at once)."""
    batch = batch.to(next(model.parameters()).device)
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
    """One step. As in CoRe-GD: a random number of rounds (the model works for any number), and gradient
    clipping (one bad batch cannot make a huge update)."""
    iterations = max(round(random.gauss(model.iterations, 1.0)), 1)
    optimizer.zero_grad()
    value = batch_loss(model, batch, weights, augment=True, iterations=iterations, size=random.choice(SIZES), distill=distill)
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()
    return value.item()


@torch.no_grad()
def validation_loss(model, graphs, weights, batch_size=32, distill=0.0):
    model.eval()
    # every size in turn (always the same ones for the same batches, so the epochs compare)
    total = sum(float(batch_loss(model, b, weights, size=SIZES[k % len(SIZES)], distill=distill)) * b.num_graphs
                for k, b in enumerate(DataLoader(graphs, batch_size=batch_size)))
    model.train()
    return total / len(graphs)


def train(model, graphs, val_graphs, weights, epochs, lr, batch_size, patience, distill=0.0):
    """Adam, with early stopping on the validation loss: keeps the best epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        losses = [train_step(model, b, weights, optimizer, distill) for b in tqdm(DataLoader(graphs, batch_size=batch_size, shuffle=True),
                                                                          desc=f"Epoch {epoch}/{epochs}", leave=False)]
        val = validation_loss(model, val_graphs, weights, batch_size, distill)
        print(f"Epoch {epoch}: train_loss = {sum(losses) / len(losses):.4f}, val_loss = {val:.4f}")
        if val < best:
            best, best_state, bad_epochs = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)


def main(out_path, weights, epochs, lr, patience, init_path=None, batch_size=4, data_dir=Path("data/rome"), seed=SEED,
         distill=0.0):
    """Train (from scratch, or from init_path to fine-tune) and save the model with its loss weights.
    seed: the same for every run, so that two recipes are compared on the same random draws.
    distill: weight of the distance to the refined drawing (phase 3)."""
    train_files, val_files, _ = split_dataset(data_dir)
    graphs = load_dataset(data_dir)
    random.seed(seed)
    torch.manual_seed(seed)  # also the GPU generators
    train_graphs, val_graphs = [graphs[p.stem] for p in train_files], [graphs[p.stem] for p in val_files]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if init_path is None:
        model = LayoutModel(train_graphs[0].x.shape[1], hidden=64, width=500, height=500).to(device)
    else:  # the model of the previous phase (phase 2 adds the auxiliary head)
        checkpoint = torch.load(init_path, map_location="cpu")
        model = LayoutModel(**{**checkpoint["config"], "aux_head": True})
        model.load_state_dict(checkpoint["state_dict"], strict=False)  # the new head starts from scratch
        model = model.to(device).train()
    train(model, train_graphs, val_graphs, weights, epochs, lr, batch_size, patience, distill)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": model.config,
                "loss_weights": weights}, out_path)


@torch.no_grad()
def balanced_weights(path, base_weights, names, share=0.1, data_dir=Path("data/rome"), batch_size=32):
    """Weights of phase 2: each metric of names weighs share (10 %) of the phase-1 loss, on average over the
    phase-1 drawings of the validation split (the balancing of DeepGD's Adaptive Weight)."""
    from infer import load_model
    _, val_files, _ = split_dataset(data_dir)
    graphs = load_dataset(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(path).to(device)
    sums = dict.fromkeys(["base"] + names, 0.0)
    for k, b in enumerate(DataLoader([graphs[p.stem] for p in val_files], batch_size=batch_size)):
        b = b.to(device)
        layout = model(b, None, *SIZES[k % len(SIZES)])
        sums["base"] += float(loss(layout, b, base_weights))
        for name in names:
            sums[name] += float(METRICS[name](layout, b))
    weights = dict(base_weights)
    for name in names:
        weights[name] = round(share * sums["base"] / max(sums[name], 1e-4 * sums["base"]), 6)
    print("phase 2 weights:", weights)
    return weights


if __name__ == "__main__":
    main(Path("runs/model_phase1.pt"), PHASE_1_WEIGHTS, epochs=30, lr=2e-4, patience=4)
    weights = balanced_weights(Path("runs/model_phase1.pt"), PHASE_1_WEIGHTS, PHASE_2_METRICS + list(RULES))
    for name, factor in {**RULES, **CROSSINGS}.items():
        weights[name] *= factor
    main(Path("runs/model_phase2.pt"), weights, epochs=8, lr=1e-4, patience=3, init_path=Path("runs/model_phase1.pt"))
    main(Path("runs/model.pt"), weights, epochs=DISTILL_EPOCHS, lr=1e-4, patience=3, init_path=Path("runs/model_phase2.pt"),
         distill=DISTILL)
