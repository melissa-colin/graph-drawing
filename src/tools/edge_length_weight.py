"""Choose the weight of edge_length: refine the drawings of a waypoint model with several weights, and
compare how many edges stay bent against what the curves bring (angles, edges over nodes, crossings).

Run from the project root:  python src/tools/edge_length_weight.py
The settings are the constants at the top of the file (MODEL, WEIGHTS, ...).

Why not loss_weights.py: its methods balance the metrics (same value, gradient or speed for each), which
suits objectives such as crossings or overlaps. edge_length is a brake ("do not bend without reason"): its
weight sets a trade-off, bent edges against better angles and fewer edges over nodes, that no balancing
method knows. This tool measures that trade-off directly. Balancing gives a starting point: weight x mean
value of about 3 to 4, as the other metrics of PHASE_2_WEIGHTS, i.e. 60 to 80 for a mean of 0.05.

Method: the model draws every validation graph once (ROUNDS rounds), then refine.refine runs STEPS steps
on positions and waypoints with REFINE_WEIGHTS + edge_length at each weight of WEIGHTS. Refinement moves
the waypoints graph by graph, so it shows the effect of the weight without training a model per weight.
It is an indication only: a model trained with the weight predicts the waypoints for all graphs at once.
Pick the smallest weight that strongly reduces the bent edges while keeping most of the gains on angles
and edges over nodes, then check it by training (train.py, PHASE_2_WEIGHTS).

Outputs, in OUT: results.csv (one row per weight) and one image per rendered graph (one column per weight).
"""
import csv
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/

from data.input import load_dataset, split_dataset
from data.output import save_png
from infer import load_model
from loss import Loss
from metrics.edge_crossings import count_crossings
from refine import ROUNDS, STEPS, refine
from train import REFINE_WEIGHTS
from waypoints import locate_waypoints

# ----------------------------------------------------------------------------- settings
MODEL = Path("runs/waypoints/model_waypoints.pt")   # a model with a waypoint head
DATA_DIR = Path("data/rome")
WEIGHTS = [0.0, 20.0, 80.0, 300.0, 1000.0]  # weights of edge_length to compare
MAX_GRAPHS = None       # validation graphs used (None: all); fewer for a quick run
BATCH_SIZE = 64         # graphs refined together (each keeps its own positions)
BENT_PX = 2.0           # an edge counts as bent when a waypoint is more than this off the straight segment
RENDERED = (0.2, 0.5, 0.8, 0.95)  # graphs rendered: quantiles of the validation graphs sorted by edge count
CORNER_RADIUS = 6.0     # rounding of the corners in the images, in pixels
OUT = Path("runs/waypoints/resultats/edge_length_weight")
SEED = 0

# Metrics measured on every drawing (keys of Loss), then the number of crossings and the bent edges.
MEASURED = ["stress", "node_overlaps", "edge_anlges", "edge_node_overlaps", "edge_length"]
COLUMNS = MEASURED + ["crossings", "bent", "median_offset"]


def bent_stats(layout, graph):
    """Number of bent edges, and the largest |offset| of each edge (E,), in pixels."""
    _, offsets = locate_waypoints(layout.positions, graph.edge_index, layout.waypoints)
    largest = offsets.abs().amax(dim=1)  # (E,): the farthest waypoint of each edge
    return int((largest > BENT_PX).sum()), largest


def measure(layouts, batches, metric_fn):
    """Mean over the graphs of each measured metric, share of bent edges and median offset of the edges."""
    totals = dict.fromkeys(MEASURED + ["crossings"], 0.0)
    bent, edges, largest = 0, 0, []
    for layout, batch in zip(layouts, batches):
        with torch.no_grad():
            _, values = metric_fn(layout, batch)
            for name in MEASURED:
                totals[name] += float(values[name]) * batch.num_graphs
            totals["crossings"] += float(count_crossings(layout, batch)) * batch.num_graphs
            n_bent, per_edge = bent_stats(layout, batch)
        bent += n_bent
        edges += per_edge.numel()
        largest.append(per_edge)
    n_graphs = sum(batch.num_graphs for batch in batches)
    row = {name: value / n_graphs for name, value in totals.items()}
    row["bent"] = bent / max(edges, 1)
    row["median_offset"] = float(torch.cat(largest).median())
    return row


def render(model, graphs, weights, bounds, out):
    """One image per graph: its refined drawing for each weight, side by side."""
    tmp = Path(tempfile.mkdtemp())
    for k, graph in enumerate(graphs, 1):
        with torch.no_grad():
            start = model(graph, ROUNDS)
        images = []
        for weight in weights:
            torch.manual_seed(SEED)
            layout = refine(start, graph, Loss({**REFINE_WEIGHTS, "edge_length": weight}), STEPS, **bounds)
            layout = replace(layout, corner_radius=CORNER_RADIUS)
            n_bent, largest = bent_stats(layout, graph)
            save_png(layout, graph, tmp / "drawing.png", edge_mode="rounded")
            image = Image.open(tmp / "drawing.png").convert("RGB")
            label = (f"edge_length {weight:g}: {int(count_crossings(layout, graph))} croisements, "
                     f"{n_bent}/{largest.numel()} aretes courbees")
            ImageDraw.Draw(image).text((8, 8), label, fill=(200, 0, 0))
            images.append(image)
        w, h = images[0].size
        sheet = Image.new("RGB", (len(images) * (w + 10) - 10, h), (180, 180, 180))
        for c, image in enumerate(images):
            sheet.paste(image, (c * (w + 10), 0))
        name = f"{k}_{graph.name}_{graph.num_nodes}noeuds_{graph.edge_index.shape[1]}aretes.png"
        sheet.save(out / name)


def main():
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(MODEL)
    if model.waypoint_head is None:
        raise ValueError(f"{MODEL} has no waypoint head: edge_length is 0 on its drawings")
    # same bounds as refine.draw: those the model was built with
    bounds = {key: model.config[key] for key in ("max_offset", "min_gap") if key in model.config}

    _, val_files, _ = split_dataset(DATA_DIR)
    graphs = load_dataset(DATA_DIR)
    val = [graphs[path.stem] for path in val_files][:MAX_GRAPHS]
    print(f"{len(val)} validation graphs, model {MODEL}, weights {WEIGHTS}")

    # the model drawings are computed once and refined with every weight
    batches = list(DataLoader(val, batch_size=BATCH_SIZE, shuffle=False))
    with torch.no_grad():
        starts = [model(batch, ROUNDS) for batch in batches]
    metric_fn = Loss(dict.fromkeys(MEASURED, 1.0))

    rows = []
    model_row = measure(starts, batches, metric_fn)
    rows.append({"weight": "model only", **model_row})
    for weight in WEIGHTS:
        loss_fn = Loss({**REFINE_WEIGHTS, "edge_length": weight})
        torch.manual_seed(SEED)
        refined = [refine(start, batch, loss_fn, STEPS, **bounds)
                   for start, batch in tqdm(list(zip(starts, batches)), desc=f"edge_length {weight:g}", leave=False)]
        rows.append({"weight": weight, **measure(refined, batches, metric_fn)})

    header = f"{'edge_length':>12}" + "".join(f"{name:>20}" for name in COLUMNS)
    print("\n" + header)
    for row in rows:
        cells = "".join(f"{row[name]:>20.1%}" if name == "bent" else f"{row[name]:>20.4f}" for name in COLUMNS)
        print(f"{str(row['weight']):>12}{cells}")
    with open(OUT / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["weight"] + COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    by_size = sorted(val, key=lambda graph: graph.edge_index.shape[1])
    shown = [by_size[int(q * (len(by_size) - 1))] for q in RENDERED]
    render(model, shown, WEIGHTS, bounds, OUT)
    print(f"\nresults.csv and {len(shown)} images in {OUT}")


if __name__ == "__main__":
    main()
