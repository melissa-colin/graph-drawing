"""Synthetic graphs that look like Rome (calibrated on its training split: 52 nodes on average, 1.29 edges per node,
19 % leaves, 38 % nodes of degree 2): a random tree that grows in chains, then extra edges closing short cycles.
Saved as edge lists, the same file for every method. python gen_synth.py N out.pt"""
import random, sys
from pathlib import Path
import networkx as nx
import torch
sys.path.insert(0, "src")
from data import load_dataset, split_dataset

N, OUT = int(sys.argv[1]), Path(sys.argv[2])
gs = load_dataset(Path("data/rome"))
sizes = [gs[p.stem].num_nodes for p in split_dataset(Path("data/rome"))[0]]
rng = random.Random(2026)


def synth(n):
    G = nx.Graph(); G.add_node(0)
    for i in range(1, n):  # chains: the newest node is often the parent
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


graphs = [synth(rng.choice(sizes)) for _ in range(N)]
deg = [d for G in graphs[:2000] for _, d in G.degree()]
print("nodes %.1f, edges/node %.2f, leaves %.2f, degree 2 %.2f" % (
    sum(G.number_of_nodes() for G in graphs) / N, sum(G.number_of_edges() / G.number_of_nodes() for G in graphs) / N,
    sum(d == 1 for d in deg) / len(deg), sum(d == 2 for d in deg) / len(deg)))
torch.save([(G.number_of_nodes(), list(G.edges())) for G in graphs], OUT)
print("written", OUT)
