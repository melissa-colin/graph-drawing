"""Draw a graph: the model, then a few Adam steps directly on the positions (refinement), which remove the
small defects left (overlapping nodes, edges over nodes, small angles) without degrading the stress.

    python src/infer.py runs/model.pt graph.graphml out.png      (also writes out.json)
"""
import argparse
from pathlib import Path

import torch

from data import Layout, load_graphml, save_png, save_positions
from metrics import loss
from model import LayoutModel
from train import REFINE_WEIGHTS

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)
STEPS = 25   # refinement steps; chosen on the validation split


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu")
    config = dict(checkpoint["config"])
    if config.pop("head", "separable") != "separable":  # saved before 15/11/2026
        raise ValueError(f"{path}: old model with the full soft-argmax head, no longer supported")
    config.pop("dropout", None)
    model = LayoutModel(**config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def refine(layout, graph, weights=REFINE_WEIGHTS, steps=STEPS, lr=1.0, margin=4.0):
    """Adam steps on the positions (lr: about 1 pixel per step), kept inside the frame. Works on a batch."""
    positions = layout.positions.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([positions], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            loss(Layout(positions, layout.width, layout.height), graph, weights).backward()
            optimizer.step()
            with torch.no_grad():
                positions[:, 0].clamp_(margin, layout.width - margin)
                positions[:, 1].clamp_(margin, layout.height - margin)
    return Layout(positions.detach(), layout.width, layout.height)


def draw(model, graph, rounds=ROUNDS, steps=STEPS):
    """The model, then the refinement. A single graph is refined on the CPU: its tensors are tiny, and on a
    GPU launching hundreds of small operations per step costs more than computing them (2.4 times slower)."""
    with torch.no_grad():
        layout = model(graph, rounds)
    if steps <= 0:
        return layout
    if getattr(graph, "batch", None) is None:
        device = layout.positions.device
        refined = refine(Layout(layout.positions.cpu(), layout.width, layout.height), graph.cpu(), steps=steps)
        return Layout(refined.positions.to(device), layout.width, layout.height)
    return refine(layout, graph, steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a graph with a trained model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("graphml", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--steps", type=int, default=STEPS, help="refinement steps (0: model only)")
    args = parser.parse_args()
    graph = load_graphml(args.graphml)
    layout = draw(load_model(args.model), graph, args.rounds, args.steps)
    save_png(layout, graph, args.out_png)
    save_positions(layout, graph, args.out_png.with_suffix(".json"))
