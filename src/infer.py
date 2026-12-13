# ---------- modif ------------
# """Draw a graph: the model, then a few Adam steps directly on the positions (refinement), which remove the
# small defects left (overlapping nodes, edges over nodes, small angles) without degrading the stress.
#
#     python src/infer.py runs/model.pt graph.graphml out.png      (also writes out.json)
# """
# ---------- fin modif ------------
"""Draw a graph in an image of any size: the model, then a few Adam steps directly on the positions
(refinement) with the loss of the end of training, which remove the small defects left.

    python src/infer.py runs/model.pt graph.graphml out.png --width 1920 --height 1080   (also writes out.json)
"""
import argparse
from pathlib import Path

import torch

from data import Layout, load_graphml, save_png, save_positions
# ---------- modif ------------
# from metrics import loss
from metrics import loss, node_graph, per_graph
# ---------- fin modif ------------
# ---------- modif ------------
# from model import LayoutModel
from model import BEND, LayoutModel, place_waypoints, waypoint_offsets
# ---------- fin modif ------------
# ---------- modif ------------
# from train import REFINE_WEIGHTS
# ---------- fin modif ------------

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)
STEPS = 25   # refinement steps; chosen on the validation split


# ---------- modif ------------
# def load_model(path):
def load_model(path, waypoints=None):
    """waypoints: to fine-tune with curved edges a model trained without them (a new waypoint head)."""
# ---------- fin modif ------------
    checkpoint = torch.load(path, map_location="cpu")
    config = dict(checkpoint["config"])
    # ---------- modif ------------
    if waypoints is not None:
        config["waypoints"] = waypoints
    # ---------- fin modif ------------
    if config.pop("head", "separable") != "separable":  # saved before 15/11/2026
        raise ValueError(f"{path}: old model with the full soft-argmax head, no longer supported")
    config.pop("dropout", None)
    model = LayoutModel(**config)
    # ---------- modif ------------
    # model.load_state_dict(checkpoint["state_dict"])
    model.load_state_dict(checkpoint["state_dict"], strict=waypoints is None)  # a new waypoint head starts fresh
    # ---------- fin modif ------------
    # ---------- modif ------------
    model.loss_weights = checkpoint["loss_weights"]  # the refinement uses the loss of the end of training
    # ---------- fin modif ------------
    return model.eval()


# ---------- modif ------------
# def refine(layout, graph, weights=REFINE_WEIGHTS, steps=STEPS, lr=1.0, margin=4.0):
def refine(layout, graph, weights, steps=STEPS, lr=1.0, margin=4.0):
# ---------- fin modif ------------
    """Adam steps on the positions (lr: about 1 pixel per step), kept inside the frame. Works on a batch."""
    positions = layout.positions.detach().clone().requires_grad_(True)
    # ---------- modif ------------
    # optimizer = torch.optim.Adam([positions], lr=lr)
    # with torch.enable_grad():
    #     for _ in range(steps):
    #         optimizer.zero_grad()
    #         loss(Layout(positions, layout.width, layout.height), graph, weights).backward()
    #         optimizer.step()
    #         with torch.no_grad():
    #             positions[:, 0].clamp_(margin, layout.width - margin)
    #             positions[:, 1].clamp_(margin, layout.height - margin)
    # return Layout(positions.detach(), layout.width, layout.height)
    # curved edges: the offsets of the waypoints are refined too, and the waypoints follow their nodes
    u, v = graph.edge_index.to(positions.device)
    groups = [{"params": [positions], "lr": lr}]
    if layout.waypoints is not None:
        offsets = waypoint_offsets(positions[u].detach(), positions[v].detach(), layout.waypoints.detach()).requires_grad_(True)
        groups.append({"params": [offsets], "lr": 0.01})  # offsets are fractions of the edge length

    def current():
        if layout.waypoints is None:
            return Layout(positions, layout.width, layout.height)
        w = place_waypoints(positions[u], positions[v], offsets)
        w = torch.stack((w[..., 0].clamp(margin, layout.width - margin), w[..., 1].clamp(margin, layout.height - margin)), dim=-1)
        return Layout(positions, layout.width, layout.height, w)

    optimizer = torch.optim.Adam(groups)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            loss(current(), graph, weights).backward()
            optimizer.step()
            with torch.no_grad():
                positions[:, 0].clamp_(margin, layout.width - margin)
                positions[:, 1].clamp_(margin, layout.height - margin)
                if layout.waypoints is not None:
                    offsets.clamp_(-BEND, BEND)
    with torch.no_grad():
        result = current()
    return Layout(result.positions.detach(), layout.width, layout.height,
                  None if result.waypoints is None else result.waypoints.detach())
    # ---------- fin modif ------------


# ---------- modif ------------
def center(layout, graph):
    """Moves each drawing to the middle of the image: on a wide screen, a drawing that keeps its shape only
    fills the height, and the model leaves the free space on one side."""
    pos = layout.positions
    index, num_graphs = node_graph(graph, pos.device)
    shift = torch.stack([(size - per_graph(pos[:, k], index, num_graphs, "amax") - per_graph(pos[:, k], index, num_graphs, "amin")) / 2
                         for k, size in ((0, layout.width), (1, layout.height))], dim=1)
    # return Layout(pos + shift[index], layout.width, layout.height)
    if layout.waypoints is None:
        return Layout(pos + shift[index], layout.width, layout.height)
    edge_shift = shift[index[graph.edge_index[0].to(pos.device)]]
    return Layout(pos + shift[index], layout.width, layout.height, layout.waypoints + edge_shift[:, None])
# ---------- fin modif ------------


# ---------- modif ------------
# def draw(model, graph, rounds=ROUNDS, steps=STEPS):
def draw(model, graph, rounds=ROUNDS, steps=STEPS, width=None, height=None):
# ---------- fin modif ------------
    """The model, then the refinement. A single graph is refined on the CPU: its tensors are tiny, and on a
    GPU launching hundreds of small operations per step costs more than computing them (2.4 times slower)."""
    with torch.no_grad():
        # ---------- modif ------------
        # layout = model(graph, rounds)
        layout = model(graph, rounds, width, height)
        # ---------- fin modif ------------
    # ---------- modif ------------
    # if steps <= 0:
    #     return layout
    # if getattr(graph, "batch", None) is None:
    #     device = layout.positions.device
    #     refined = refine(Layout(layout.positions.cpu(), layout.width, layout.height), graph.cpu(), steps=steps)
    #     return Layout(refined.positions.to(device), layout.width, layout.height)
    # return refine(layout, graph, steps=steps)
    if steps <= 0:
        return center(layout, graph)
    if getattr(graph, "batch", None) is None:
        device = layout.positions.device
        # ---------- modif ------------
        # refined = refine(Layout(layout.positions.cpu(), layout.width, layout.height), graph.cpu(), model.loss_weights, steps)
        # return center(Layout(refined.positions.to(device), layout.width, layout.height), graph)
        cpu = Layout(layout.positions.cpu(), layout.width, layout.height,
                     None if layout.waypoints is None else layout.waypoints.cpu())
        refined = refine(cpu, graph.cpu(), model.loss_weights, steps)
        return center(Layout(refined.positions.to(device), layout.width, layout.height,
                             None if refined.waypoints is None else refined.waypoints.to(device)), graph)
        # ---------- fin modif ------------
    return center(refine(layout, graph, model.loss_weights, steps), graph)
    # ---------- fin modif ------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a graph with a trained model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("graphml", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--steps", type=int, default=STEPS, help="refinement steps (0: model only)")
    # ---------- modif ------------
    parser.add_argument("--width", type=int, default=500)
    parser.add_argument("--height", type=int, default=500)
    # ---------- fin modif ------------
    args = parser.parse_args()
    graph = load_graphml(args.graphml)
    # ---------- modif ------------
    # layout = draw(load_model(args.model), graph, args.rounds, args.steps)
    layout = draw(load_model(args.model), graph, args.rounds, args.steps, args.width, args.height)
    # ---------- fin modif ------------
    save_png(layout, graph, args.out_png)
    save_positions(layout, graph, args.out_png.with_suffix(".json"))
