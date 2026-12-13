"""Draw a graph in an image of any size: the model, then a few Adam steps directly on the positions
(refinement) with the loss of the end of training, which remove the small defects left.

    python src/infer.py runs/model.pt graph.graphml out.png --width 1920 --height 1080   (also writes out.json)
"""
import argparse
from pathlib import Path

import torch

from data import Layout, load_graphml, save_png, save_positions
from metrics import loss, node_graph, per_graph
from model import BEND, LayoutModel, inside, place_waypoints, waypoint_offsets

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)
STEPS = 25   # refinement steps; chosen on the validation split


def load_model(path, waypoints=None):
    """waypoints: to fine-tune with curved edges a model trained without them (a new waypoint head)."""
    checkpoint = torch.load(path, map_location="cpu")
    config = dict(checkpoint["config"])
    if waypoints is not None:
        config["waypoints"] = waypoints
    if config.pop("head", "separable") != "separable":  # saved before 15/11/2026
        raise ValueError(f"{path}: old model with the full soft-argmax head, no longer supported")
    config.pop("dropout", None)
    model = LayoutModel(**config)
    model.load_state_dict(checkpoint["state_dict"], strict=waypoints is None)  # a new waypoint head starts fresh
    model.loss_weights = checkpoint["loss_weights"]  # the refinement uses the loss of the end of training
    return model.eval()


def refine(layout, graph, weights, steps=STEPS, lr=1.0, margin=4.0):
    """Adam steps on the positions (lr: about 1 pixel per step), kept inside the frame. Works on a batch."""
    positions = layout.positions.detach().clone().requires_grad_(True)
    # curved edges: the offsets of the waypoints are refined too, and the waypoints follow their nodes
    u, v = graph.edge_index.to(positions.device)
    groups = [{"params": [positions], "lr": lr}]
    if layout.waypoints is not None:
        offsets = waypoint_offsets(positions[u].detach(), positions[v].detach(), layout.waypoints.detach()).requires_grad_(True)
        groups.append({"params": [offsets], "lr": 0.01})  # offsets are fractions of the edge length

    def current():
        if layout.waypoints is None:
            return Layout(positions, layout.width, layout.height)
        waypoints = place_waypoints(positions[u], positions[v], offsets)
        return Layout(positions, layout.width, layout.height, inside(waypoints, layout.width, layout.height, margin))

    optimizer = torch.optim.Adam(groups)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            loss(current(), graph, weights).backward()
            optimizer.step()
            with torch.no_grad():
                positions.copy_(inside(positions, layout.width, layout.height, margin))
                if layout.waypoints is not None:
                    offsets.clamp_(-BEND, BEND)
    with torch.no_grad():
        final = current()
    return Layout(positions.detach(), layout.width, layout.height, final.waypoints)


def center(layout, graph):
    """Moves each drawing to the middle of the image: on a wide screen, a drawing that keeps its shape only
    fills the height, and the model leaves the free space on one side."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    shift = torch.stack([(size - per_graph(pos[:, k], index, num_graphs, "amax") - per_graph(pos[:, k], index, num_graphs, "amin")) / 2
                         for k, size in ((0, layout.width), (1, layout.height))], dim=1)
    if layout.waypoints is None:
        return Layout(pos + shift[index], layout.width, layout.height)
    edge_shift = shift[index[graph.edge_index[0].to(pos.device)]]
    return Layout(pos + shift[index], layout.width, layout.height, layout.waypoints + edge_shift[:, None])


def draw(model, graph, rounds=ROUNDS, steps=STEPS, width=None, height=None):
    """The model, then the refinement. A single graph is refined on the CPU: its tensors are tiny, and on a
    GPU launching hundreds of small operations per step costs more than computing them (2.4 times slower)."""
    with torch.no_grad():
        layout = model(graph, rounds, width, height)
    if steps <= 0:
        return center(layout, graph)
    if getattr(graph, "batch", None) is None:
        device = layout.positions.device
        refined = refine(layout.to("cpu"), graph.cpu(), model.loss_weights, steps)
        return center(refined.to(device), graph)
    return center(refine(layout, graph, model.loss_weights, steps), graph)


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
