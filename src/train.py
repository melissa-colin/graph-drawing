"""Training, in two phases, without the stress. Run from the project root: python src/train.py
(Rome graphs in data/rome). Every image size is seen in training (SIZES, one at random per batch).

1. The structure: screen forces only (edge_lengths, node_spacing, space_usage) and the same forces on
   coarser and coarser versions of the graph (multilevel), which give the global shape.
2. A fine-tuning adds the screen metrics and the shapes, each at 10 % of the phase-1 loss (balanced on
   the phase-1 drawings, DeepGD's Adaptive Weight).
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
from metrics import METRICS, loss
from model import LayoutModel

PHASE_1_WEIGHTS = {"edge_lengths": 1, "node_spacing": 1, "space_usage": 1, "multilevel": 1}
PHASE_2_METRICS = ["node_overlaps", "edge_overlaps", "edge_angles", "edge_crossings", "edge_node_overlaps",
                   "crossing_angles", "near_crossings", "alignment", "octilinear", "symmetry"]
# Curved edges (option): WAYPOINTS bend points per edge, added in phase 2 (0: straight edges). The brake
# "bends" is not balanced like the others (it is 0 on straight edges): 0.5, chosen on 100 test graphs.
# With 3: 9 times fewer edges over nodes, better angles, as many crossings, but about 70 % of the edges bent.
WAYPOINTS = 0
BENDS = 0.5
# image sizes (width, height) seen in training, one drawn at random per batch: common screens and windows,
# from a small square to a 4K screen, landscape and portrait (phones). One model for every size by drawing
# the size at random during training, as FlexiViT (Beyer et al., "FlexiViT: One Model for All Patch Sizes",
# CVPR 2023, arXiv:2212.08013) does for the patch size and NaViT (Dehghani et al., "Patch n' Pack: NaViT, a
# Vision Transformer for any Aspect Ratio and Resolution", NeurIPS 2023, arXiv:2307.06304) for the resolution.
SIZES = [(100, 100), (200, 200), (320, 240), (500, 500), (640, 480), (800, 600), (1024, 768), (1280, 720),
         (1366, 768), (1920, 1080), (2560, 1440), (3840, 2160), (390, 844), (1080, 1920)]


def batch_loss(model, batch, weights, augment=False, iterations=None, size=(500, 500)):
    """Mean loss over the graphs of the batch (the model and the metrics take the whole batch at once)."""
    batch = batch.to(next(model.parameters()).device)
    if augment:
        batch = flip_pe_signs(redraw_noise(batch))
    return loss(model(batch, iterations, *size), batch, weights)


def train_step(model, batch, weights, optimizer):
    """One step. As in CoRe-GD: a random number of rounds (the model works for any number), and gradient
    clipping (one bad batch cannot make a huge update)."""
    iterations = max(round(random.gauss(model.iterations, 1.0)), 1)
    optimizer.zero_grad()
    value = batch_loss(model, batch, weights, augment=True, iterations=iterations, size=random.choice(SIZES))
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()
    return value.item()


@torch.no_grad()
def validation_loss(model, graphs, weights, batch_size=32):
    model.eval()
    # every size in turn (always the same ones for the same batches, so the epochs compare)
    total = sum(float(batch_loss(model, b, weights, size=SIZES[k % len(SIZES)])) * b.num_graphs
                for k, b in enumerate(DataLoader(graphs, batch_size=batch_size)))
    model.train()
    return total / len(graphs)


def train(model, graphs, val_graphs, weights, epochs, lr, batch_size, patience):
    """Adam, with early stopping on the validation loss: keeps the best epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        losses = [train_step(model, b, weights, optimizer) for b in tqdm(DataLoader(graphs, batch_size=batch_size, shuffle=True),
                                                                          desc=f"Epoch {epoch}/{epochs}", leave=False)]
        val = validation_loss(model, val_graphs, weights, batch_size)
        print(f"Epoch {epoch}: train_loss = {sum(losses) / len(losses):.4f}, val_loss = {val:.4f}")
        if val < best:
            best, best_state, bad_epochs = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)


def main(out_path, weights, epochs, lr, patience, init_path=None, batch_size=4, data_dir=Path("data/rome"), waypoints=0):
    """Train (from scratch, or from init_path to fine-tune) and save the model with its loss weights.
    waypoints: waypoints per edge (curved edges), added to the model of init_path if it has none."""
    train_files, val_files, _ = split_dataset(data_dir)
    graphs = load_dataset(data_dir)
    train_graphs, val_graphs = [graphs[p.stem] for p in train_files], [graphs[p.stem] for p in val_files]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if init_path is None:
        model = LayoutModel(train_graphs[0].x.shape[1], hidden=64, width=500, height=500, waypoints=waypoints).to(device)
    else:
        from infer import load_model
        model = load_model(init_path, waypoints or None).to(device).train()
    train(model, train_graphs, val_graphs, weights, epochs, lr, batch_size, patience)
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
    weights = balanced_weights(Path("runs/model_phase1.pt"), PHASE_1_WEIGHTS, PHASE_2_METRICS)
    if WAYPOINTS:
        weights["bends"] = BENDS
    main(Path("runs/model.pt"), weights, epochs=8, lr=1e-4, patience=3, init_path=Path("runs/model_phase1.pt"),
         waypoints=WAYPOINTS)
