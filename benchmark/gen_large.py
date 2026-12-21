"""Large training graphs, 100 to 1000 nodes (log-uniform), of several kinds so that the model sees more than Rome:
Rome-like (the generator of gen_synth.py), Delaunay triangulations, grids with holes, random geometric graphs, trees
and sparse scale-free graphs (Barabasi-Albert). Other seeds than the test sets of build_datasets.py.
Saved as edge lists: {"train": [...], "val": [...]}. python gen_large.py N_TRAIN N_VAL out.pt"""
import math, random, sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch
from scipy.spatial import Delaunay

N_TRAIN, N_VAL, OUT = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
rng = random.Random(2027)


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


def grid(n):  # a grid of about n nodes, with 10 to 30 % of its edges taken off
    w = max(3, round(math.sqrt(n * rng.uniform(0.5, 2))))
    G = nx.grid_2d_graph(w, max(3, round(n / w)))
    drop = rng.uniform(0.1, 0.3)
    G.remove_edges_from([e for e in list(G.edges()) if rng.random() < drop])
    return G


def geometric(n):  # random points, linked when close (about 3 neighbours each)
    return nx.random_geometric_graph(n, math.sqrt(3.2 / (math.pi * n)), seed=rng.randrange(10 ** 9))


def tree(n):
    return nx.random_labeled_tree(n, seed=rng.randrange(10 ** 9))


def scale_free(n):
    return nx.barabasi_albert_graph(n, rng.choice((1, 2)), seed=rng.randrange(10 ** 9))


KINDS = [rome_like, delaunay, grid, geometric, tree, scale_free]


def pack(G):
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G = nx.convert_node_labels_to_integers(G)
    return G.number_of_nodes(), [(int(u), int(v)) for u, v in G.edges()]


def make(count):
    out = []
    while len(out) < count:
        n = round(math.exp(rng.uniform(math.log(100), math.log(1000))))
        g = pack(KINDS[len(out) % len(KINDS)](n))
        if g[0] >= 50:
            out.append(g)
    return out


data = {"train": make(N_TRAIN), "val": make(N_VAL)}
torch.save(data, OUT)
for k, v in data.items():
    print(k, len(v), "graphs, mean nodes %.0f, mean edges %.0f, max nodes %d" % (
        np.mean([n for n, _ in v]), np.mean([len(e) for _, e in v]), max(n for n, _ in v)))
