"""Test sets beyond Rome, saved as edge lists (datasets.pt): North (graphdrawing.org, largest connected component of
each graph, undirected), Rome-like synthetic graphs of 250, 500 and 1000 nodes (the generator of gen_synth.py, another
seed) and Delaunay triangulations of random points (250, 500 and 1000 nodes). python build_datasets.py north_dir"""
import random, sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch
from scipy.spatial import Delaunay

rng = random.Random(7)


def rome_like(n):  # as gen_synth.py
    G = nx.Graph(); G.add_node(0)
    for i in range(1, n):
        G.add_edge(i, i - 1 if rng.random() < 0.45 else rng.randrange(i))
    extra = round(n * rng.uniform(1.12, 1.45)) - (n - 1)
    for _ in range(50 * max(extra, 1)):
        if extra <= 0:
            break
        u = rng.randrange(n)
        near = [v for v, d in nx.single_source_shortest_path_length(G, u, cutoff=5).items() if d >= 2]
        if near:
            v = rng.choice(near)
            if not G.has_edge(u, v):
                G.add_edge(u, v); extra -= 1
    return G


def delaunay(n):
    pts = np.random.default_rng(rng.randrange(10 ** 9)).random((n, 2))
    G = nx.Graph(); G.add_nodes_from(range(n))
    for a, b, c in Delaunay(pts).simplices:
        G.add_edges_from([(a, b), (b, c), (a, c)])
    return G


def pack(G):
    G = nx.convert_node_labels_to_integers(G)
    return G.number_of_nodes(), [(int(u), int(v)) for u, v in G.edges()]


out = {"north": []}
for f in sorted(Path(sys.argv[1]).glob("*.graphml")):
    G = nx.Graph(nx.read_graphml(f).to_undirected())
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    if G.number_of_nodes() >= 10:
        out["north"].append(pack(G))
for n in (250, 500, 1000):
    out[f"rome_like_{n}"] = [pack(rome_like(n)) for _ in range(30)]
    out[f"delaunay_{n}"] = [pack(delaunay(n)) for _ in range(30)]
torch.save(out, "datasets.pt")
for k, v in out.items():
    print(k, len(v), "graphs, mean nodes %.0f, mean edges %.0f" % (np.mean([n for n, _ in v]), np.mean([len(e) for _, e in v])))
