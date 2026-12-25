"""Our models only, with their retouches (infer.draw), on Rome (1000 test graphs, 6 screens), North (6 screens) and the
generated graphs of datasets.pt (Rome-like and Delaunay, 250 / 500 / 1000 nodes, 3 large screens).
Screen measures and the (GD)^2 measures, mean over the graphs then the screens.
python benchmark/eval_modeles.py DATASETS_PT OUT_MD NAME=CHECKPOINT ... (NAME=CHECKPOINT:brut: the model alone, without
the retouches)"""
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
import networkx as nx
import numpy as np
import torch
from data import graph_input, load_dataset, split_dataset
from evaluation import MEASURES
from infer import ROUNDS, draw, load_model

DATASETS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = {a.split("=")[0]: load_model(Path(a.split("=")[1].removesuffix(":brut"))) for a in sys.argv[3:]}
RAW = {a.split("=")[0] for a in sys.argv[3:] if a.endswith(":brut")}


def drawing(k, m, h, W, H):
    if k in RAW:
        with torch.no_grad():
            return m(h, ROUNDS, W, H).positions
    return draw(m, h, ROUNDS, W, H).positions


SMALL = [(500, 500), (800, 600), (1280, 720), (1920, 1080), (390, 844), (1080, 1920)]
LARGE = [(1280, 720), (1920, 1080), (3840, 2160)]
R = 4.0


def crossings(P, g):
    e = g.edge_index.t(); a, b = P[e[:, 0]], P[e[:, 1]]
    def orient(p, q, r): return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    A1, B1 = a[:, None], b[:, None]; A2, B2 = a[None], b[None]
    cross = (orient(A1, B1, A2) * orient(A1, B1, B2) < 0) & (orient(A2, B2, A1) * orient(A2, B2, B1) < 0)
    sh = (e[:, None, 0] == e[None, :, 0]) | (e[:, None, 0] == e[None, :, 1]) | (e[:, None, 1] == e[None, :, 0]) | (e[:, None, 1] == e[None, :, 1])
    return int((cross & ~sh).triu(1).sum())


def edges_on_nodes(P, g, reach=R + 0.5):
    u, v = g.edge_index
    a, b = P[u], P[v]; ab = b - a
    t = (((P[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
    d = (a[None] + t[..., None] * ab[None] - P[:, None]).norm(dim=-1)
    n = torch.arange(P.shape[0])[:, None]
    return int(((d < reach) & (u[None] != n) & (v[None] != n)).sum())


def overlaps(P):  # share of node pairs whose disks overlap, as in compare.py
    D = torch.cdist(P, P); n = len(P); return float(((D < 2 * R).sum() - n) / max(n * (n - 1), 1))


def stress(P, g):  # normalized stress after the best uniform scaling, as in compare.py (nan without distances)
    if getattr(g, "dist_index", None) is None:
        return float("nan")
    i, j = g.dist_index; d = g.dist_value; e = (P[i] - P[j]).norm(dim=1)
    w = d ** -2; s = (w * e * d).sum() / (w * e * e).sum()
    return float((w * (s * e - d) ** 2).sum() / len(d))


NAMES = ["croisements", "arêtes sur un nœud", "écran utilisé (%)", "nœuds superposés (%)", "stress"] + list(MEASURES)


def measures(P, g, W, H):
    P = P.float().cpu(); span = P.max(0).values - P.min(0).values
    return [crossings(P, g), edges_on_nodes(P, g), 100 * float(span[0] * span[1]) / (W * H), 100 * overlaps(P), stress(P, g)] + \
           [f(P.double(), g) for f, _ in MEASURES.values()]


def evaluate(graphs, screens):
    res = {k: [] for k in MODELS}
    for n, h in enumerate(graphs):
        for k, m in MODELS.items():
            res[k].append(np.mean([measures(drawing(k, m, h, W, H), h, W, H) for W, H in screens], axis=0))
        if n % 100 == 0:
            print(n, flush=True)
    return {k: list(np.mean(v, axis=0)) for k, v in res.items()}


def from_edges(name, n, edges):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    return graph_input(G, name, distances=False)


def with_distances(h, g):  # the graph distances of the Rome dataset, for the stress
    h.dist_index, h.dist_value = g.dist_index, g.dist_value
    return h


sets = {}
data = Path("data/rome")
gs = load_dataset(data)
rome = [gs[p.stem] for p in split_dataset(data)[2]]
sets["Rome"] = ([with_distances(from_edges(g.name, g.num_nodes, g.edge_index.t().tolist()), g) for g in rome], SMALL)  # as ecrans_big.py
extra = torch.load(DATASETS)
for name, graphs in extra.items():
    sets[name] = ([from_edges(f"{name}_{k}", n, e) for k, (n, e) in enumerate(graphs)], SMALL if name == "north" else LARGE)
out = {}
lines = []
for name, (graphs, screens) in sets.items():
    print(name, len(graphs), flush=True)
    out[name] = evaluate(graphs, screens)
    lines += ["", f"{name} ({len(graphs)} graphes)", "| modèle | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    lines += [f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + " |" for k, v in out[name].items()]
    OUT.write_text("\n".join(lines) + "\n")
    OUT.with_suffix(".json").write_text(json.dumps({"names": NAMES, "results": out}, indent=1))
print("\n".join(lines))
print("fini", flush=True)
