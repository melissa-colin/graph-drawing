"""Where the screen goes: our model (big training, seed 0) after each retouch of the drawing, then fitted to the
screen (uniform scale, or each axis apart), against Kamada-Kawai fitted, stretched and stretched + retouched.
Screen measures and the (GD)^2 measures, on N Rome test graphs x the 6 screens, on the CPU.
python benchmark/diag_retouches.py CHECKPOINT N"""
import sys
from pathlib import Path
sys.path.insert(0, "src")
import networkx as nx
import numpy as np
import torch
from data import Layout, frame_margin, graph_input, load_dataset, split_dataset
from evaluation import MEASURES
from infer import center, load_model, shorten_leaves, unstick, ROUNDS

CHECKPOINT, N = Path(sys.argv[1]), int(sys.argv[2])
SCREENS = [(500, 500), (800, 600), (1280, 720), (1920, 1080), (390, 844), (1080, 1920)]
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


def fit(X, W, H, m, uniform):
    """The drawing scaled into [m, W - m] x [m, H - m]: by one factor (uniform) or each axis apart, centred."""
    X = X.float(); lo, hi = X.min(0).values, X.max(0).values
    span = (hi - lo).clamp_min(1e-9); room = torch.tensor([W - 2 * m, H - 2 * m])
    s = (room / span).min().expand(2) if uniform else room / span
    return (X - (lo + hi) / 2) * s + torch.tensor([W / 2, H / 2])


def retouch(P, h, W, H):
    return center(shorten_leaves(unstick(Layout(P.float(), W, H), h), h), h).positions


NAMES = ["croisements", "arêtes sur un nœud", "écran utilisé (%)"] + list(MEASURES)


def measures(P, g, W, H):
    span = P.max(0).values - P.min(0).values
    return [crossings(P, g), edges_on_nodes(P, g), 100 * float(span[0] * span[1]) / (W * H)] + \
           [f(P.double(), g) for f, _ in MEASURES.values()]


model = load_model(CHECKPOINT)
data = Path("data/rome")
gs = load_dataset(data)
graphs = [gs[p.stem] for p in split_dataset(data)[2]][:N]
rows = {}
def add(name, P, g, W, H):
    rows.setdefault(name, []).append(measures(P, g, W, H))

for n, g in enumerate(graphs):
    G = nx.Graph(); G.add_nodes_from(range(g.num_nodes)); G.add_edges_from(g.edge_index.t().tolist())
    h = graph_input(G, g.name, pe_dim=g.pe_dim, distances=False)
    kk = nx.kamada_kawai_layout(G); kk = torch.tensor([kk[i] for i in range(g.num_nodes)], dtype=torch.float)
    for W, H in SCREENS:
        m = frame_margin(W, H)
        with torch.no_grad():
            lay = model(h, ROUNDS, W, H)
        P0 = lay.positions.float()
        P1 = unstick(lay, h).positions
        P2 = shorten_leaves(Layout(P1, W, H), h).positions
        P3 = center(Layout(P2, W, H), h).positions
        add("1 modèle seul", P0, g, W, H)
        add("2 + arêtes décollées", P1, g, W, H)
        add("3 + feuilles raccourcies", P2, g, W, H)
        add("4 + centré (actuel)", P3, g, W, H)
        add("5 actuel + agrandi (même facteur)", fit(P3, W, H, m, True), g, W, H)
        add("6 actuel + étiré (chaque axe)", fit(P3, W, H, m, False), g, W, H)
        add("KK mis à l'échelle (4 px)", fit(kk, W, H, 4.0, True), g, W, H)
        add("KK étiré (4 px)", fit(kk, W, H, 4.0, False), g, W, H)
        add("KK étiré (4 px) + retouches", retouch(fit(kk, W, H, 4.0, False), h, W, H), g, W, H)
        add("KK étiré (même marge que nous) + retouches", retouch(fit(kk, W, H, m, False), h, W, H), g, W, H)
    if n % 50 == 0:
        print(n, flush=True)

print("| | " + " | ".join(NAMES) + " |")
print("|---|" + "---|" * len(NAMES))
for k, v in rows.items():
    print(f"| {k} | " + " | ".join(f"{x:.3f}" for x in np.mean(v, axis=0)) + " |")
