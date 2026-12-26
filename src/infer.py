"""Draw a graph in an image of any size with a trained model.

    python src/infer.py runs/model_3.pt graph.graphml out.png --width 1920 --height 1080   (also writes out.json)
"""
import argparse
import inspect
from pathlib import Path

import torch

from data import load_graphml, save_png, save_positions
from model import LayoutModel

ROUNDS = 12  # model rounds at inference (trained around 5: more rounds keep improving the drawing)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu")
    accepted = inspect.signature(LayoutModel).parameters
    model = LayoutModel(**{k: v for k, v in checkpoint["config"].items() if k in accepted})
    model.load_state_dict(checkpoint["state_dict"])
    model.loss_weights = checkpoint["loss_weights"]
    return model.eval()


@torch.no_grad()
def draw(model, graph, rounds=ROUNDS, width=None, height=None):
    return model(graph, rounds, width, height)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a graph with a trained model.")
    parser.add_argument("model", type=Path)
    parser.add_argument("graphml", type=Path)
    parser.add_argument("out_png", type=Path)
    parser.add_argument("--width", type=int, default=500)
    parser.add_argument("--height", type=int, default=500)
    args = parser.parse_args()
    graph = load_graphml(args.graphml)
    layout = draw(load_model(args.model), graph, ROUNDS, args.width, args.height)
    save_png(layout, graph, args.out_png)
    save_positions(layout, graph, args.out_png.with_suffix(".json"))
