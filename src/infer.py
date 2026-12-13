import argparse
from dataclasses import replace
from pathlib import Path

import torch

from data.input import GraphInput, load_graphml
from data.output import Layout, save_png, save_positions
from loss import Loss
from model import LayoutModel
from refine import ROUNDS, STEPS, draw
from router_net import guided_route, load_router_net
from routing import route
from train import REFINE_WEIGHTS

ROUTER_NET = Path("runs/waypoints/router_net.pt")  # default network of --route network


def load_model(model_path: Path, **overrides) -> LayoutModel:
    """Rebuild a model from a checkpoint saved by train.py.

    overrides: constructor arguments that replace those of the checkpoint. Used to fine-tune with waypoints
    a model trained without them (phase 1): load_model(path, num_waypoints=1, max_offset=30.0) adds a new
    waypoint head, which starts with zero offsets (straight edges, see WaypointHead). Its weights are the only
    ones allowed to be missing from the checkpoint.
    """
    checkpoint = torch.load(model_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unknown checkpoint format for {model_path}: {type(checkpoint)!r}")
    if "config" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint for {model_path}: expected 'config' and 'state_dict'.")

    config = dict(checkpoint["config"])
    config.pop("conv", None)  # very old checkpoints: option removed since
    config.setdefault("head", "full")  # checkpoints saved before the separable head used the full one
    # No setdefault for num_waypoints / max_offset: the constructor defaults (0: no waypoint head) are what
    # checkpoints saved before them used.
    config.update(overrides)
    model = LayoutModel(**config)
    # strict=False only so that a waypoint head added by overrides can start fresh: any other missing or
    # unexpected weight is still an error. (A shape mismatch, e.g. another num_waypoints, raises anyway.)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    missing = [key for key in missing if not key.startswith("waypoint_head.")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint {model_path} does not match the model: missing {missing}, "
                           f"unexpected {unexpected}")
    model.eval()
    return model


def infer(model_path: Path, graphml_path: Path, rounds: int = ROUNDS, steps: int = STEPS,
          routing: str = "none", router_net: Path = ROUTER_NET) -> tuple[Layout, GraphInput]:
    """Draw a graph: the model with `rounds` rounds, then `steps` refinement steps on the positions with the
    refinement loss of train.REFINE_WEIGHTS (see refine.py; steps = 0 for the model alone), then the routing
    of the edges that cross others: "none", "full" (routing.route) or "network" (router_net.guided_route,
    about 10 times faster, straight drawings only, network router_net)."""
    graph = load_graphml(graphml_path, node_size=4.0)
    model = load_model(model_path)
    layout = draw(model, graph, Loss(weights=REFINE_WEIGHTS), rounds, steps)
    if routing == "full":
        layout = route(layout, graph)
    elif routing == "network":
        layout = guided_route(layout, graph, load_router_net(router_net))
    elif routing != "none":
        raise ValueError(f"routing must be 'none', 'full' or 'network', got {routing!r}")
    return layout, graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a graph using a trained model.")
    parser.add_argument("model_path", type=Path)
    parser.add_argument("graphml_path", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="model rounds")
    parser.add_argument("--steps", type=int, default=STEPS, help="refinement steps on the positions and waypoints (0: model only)")
    parser.add_argument("--corner-radius", type=float, default=6.0,
                        help="rounding of the corners at the waypoints, in pixels (0: sharp corners)")
    parser.add_argument("--route", choices=("none", "full", "network"), default="none",
                        help="reroute the edges that cross others: full search (routing.py, slow) or search "
                             "guided by the routing network (router_net.py, straight drawings only)")
    parser.add_argument("--router-net", type=Path, default=ROUTER_NET, help="network of --route network")
    args = parser.parse_args()

    layout, graph = infer(args.model_path, args.graphml_path, args.rounds, args.steps, args.route, args.router_net)
    layout = replace(layout, corner_radius=args.corner_radius)
    save_png(layout, graph, args.out_png, edge_mode="rounded")
    save_positions(layout, graph, args.out_png.with_suffix(".json"))