
"""Compare PIL and raster rendering, then straight, raw polyline and rounded edges (waypoints)."""

from dataclasses import replace
from pathlib import Path

import networkx as nx # for the example
import numpy as np
import torch
from PIL import Image

from data.input import GraphInput
from data.output import Layout, save_png


W = H = 400
NODE_R = 7.0
EDGE_W = 1.2
NUM_WAYPOINTS = 1  # intermediate points per edge (curved edges)
CORNER_D = 12      # corner cut distance in pixels
colors = dict(node_color="#2733d6", edge_color="#888888")
OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)


def main():
    # Create graph and layout
    G = nx.karate_club_graph()
    xy = np.array(list(nx.spring_layout(G, seed=0).values()))
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * (W - 50) + 25

    layout = Layout(torch.tensor(xy, dtype=torch.float32), W, H)

    edges = list(G.edges())
    index = {n: i for i, n in enumerate(G.nodes)}

    graph = GraphInput(
        name="karate_club",
        node_ids=[str(n) for n in G.nodes],
        edge_index=torch.tensor(
            [(index[u], index[v]) for u, v in edges],
            dtype=torch.long,
        ).T.contiguous(),
        x=torch.zeros((len(G), 1)),
        node_size=torch.full((len(G),), NODE_R),
        dist=torch.zeros((len(G), len(G))),
        edge_width=EDGE_W,
    )

    # Render both modes using the existing function
    pil_path = OUT / "pil.png"
    raster_path = OUT / "raster.png"

    save_png(layout, graph, pil_path, mode="pil", **colors)
    save_png(layout, graph, raster_path, mode="raster", **colors)

    # Compare side by side
    pil = Image.open(pil_path).convert("RGB")
    raster = Image.open(raster_path).convert("RGB")

    comparison = Image.new("RGB", (2 * W, H), "white")
    comparison.paste(raster, (0, 0))
    comparison.paste(pil, (W, 0))
    comparison.save(OUT / "compare.png")

    # Curved edges: fake waypoints, each edge bent to a random side
    src = xy[graph.edge_index[0].numpy()]
    dst = xy[graph.edge_index[1].numpy()]
    direction = dst - src
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1) * 0.25   # perpendicular vector
    side = np.random.default_rng(0).choice([-1.0, 1.0], size=len(src))      # random side per edge
    waypoints = np.stack(
        [src + direction * (i + 1) / (NUM_WAYPOINTS + 1) + normal * side[:, None] * (-1) ** i for i in range(NUM_WAYPOINTS)],
        axis=1,
    )
    waypoints = np.clip(waypoints, 0, W - 1)
    layout_raw = replace(layout, waypoints=torch.tensor(waypoints, dtype=torch.float32), corner_radius=0.0)
    layout_rounded = replace(layout_raw, corner_radius=CORNER_D)

    raw_path = OUT / "raw.png"
    rounded_path = OUT / "rounded.png"
    save_png(layout_raw, graph, raw_path, **colors)
    save_png(layout_rounded, graph, rounded_path, **colors)

    # Side by side: straight (raster.png) | raw polyline | rounded
    curves = Image.new("RGB", (3 * W, H), "white")
    for i, path in enumerate((raster_path, raw_path, rounded_path)):
        curves.paste(Image.open(path).convert("RGB"), (i * W, 0))
    curves.save(OUT / "curves.png")

    print(f"Images saved in {OUT}")


if __name__ == "__main__":
    main()
