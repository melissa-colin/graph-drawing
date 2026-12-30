"""Main benchmark: our model against Kamada-Kawai, DeepGD, CoRe-GD and Fling on the 1000 Rome test graphs, on 6 screens.

Our model draws for each screen; the other methods give coordinates that are fitted into the screen without
distortion (uniform scale, centred). DeepGD and CoRe-GD use their weights retrained on our data (runs/deepgd_big.pt,
runs/core_big.pt) when present, else the Rome checkpoints shipped with CoRe-GD.
Fling (Inal & Probst, arXiv 2608.08876) is not pretrained: it fits a small network on each graph.
Measures: crossings, overlapping nodes, edges over a node they do not touch, share of the screen used, normalized
stress and the (GD)^2 measures (src/evaluation.py). Mean over the graphs, then over the screens.

Setup once:  bash benchmark/setup_baselines.sh
From the project root:  python benchmark/compare.py runs/model_0_3.pt [runs/model_1_3.pt ...]   (several: their mean)
Writes benchmark/out/compare.md and compare.json.
"""
import json
import sys
import types
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.utils import scatter as pyg_scatter, to_undirected

HERE = Path(__file__).resolve().parent
EXT = HERE / "ext"
OUT = HERE / "out"
R = 4.0  # node radius in pixels
SCREENS = [(500, 500), (800, 600), (1280, 720), (1920, 1080), (390, 844), (1080, 1920)]
dev = "cuda" if torch.cuda.is_available() else "cpu"

# pure-PyTorch stand-ins for two compiled extensions the baselines import
ts = types.ModuleType("torch_scatter")
ts.scatter = lambda src, index, dim=0, out=None, dim_size=None, reduce="sum": pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
sys.modules["torch_scatter"] = ts
tc = types.ModuleType("torch_cluster")


def knn(x, y, k, batch_x=None, batch_y=None, **kw):  # for each y: its k nearest x (self included), like torch_cluster
    d = torch.cdist(y, x)
    if batch_x is not None:
        d = d.masked_fill(batch_y[:, None] != batch_x[None, :], float("inf"))
    k = min(k, x.shape[0]); _, idx = d.topk(k, dim=1, largest=False)
    row = torch.arange(y.shape[0], device=y.device)[:, None].expand(-1, k)
    return torch.stack((row.reshape(-1), idx.reshape(-1)))


tc.knn = knn
sys.modules["torch_cluster"] = tc
sys.path[:0] = [str(EXT / "CoRe-GD"), str(EXT / "deepgd"), str(HERE.parent / "src")]

import deepgd  # noqa: E402
import neuraldrawer.network.preprocessing as core_prep  # noqa: E402
from fling import FlingStress, FlingVis  # noqa: E402
from neuraldrawer.network.model import get_model  # noqa: E402

from data import graph_input, load_dataset, split_dataset  # noqa: E402
from evaluation import MEASURES  # noqa: E402
from infer import ROUNDS, draw, load_model  # noqa: E402

# recent PyG transforms must define forward(); theirs overrides __call__, which still does the work
core_prep.AddLaplacian.forward = lambda self, data: self(data)
core_prep.AddLaplacian.__abstractmethods__ = frozenset()


def nxg(g):
    G = nx.Graph(); G.add_nodes_from(range(g.num_nodes)); G.add_edges_from(g.edge_index.t().tolist()); return G


def fit(X, W, H, m=4.0):
    """Uniform scale into the W x H screen, centred: the shape is kept."""
    X = X.float().cpu(); X = X - (X.max(0).values + X.min(0).values) / 2
    span = (X.max(0).values - X.min(0).values).clamp_min(1e-9)
    return X * min((W - 2 * m) / span[0], (H - 2 * m) / span[1]) + torch.tensor([W / 2, H / 2])


# ---------------------------------------------------------------------------------------------- baselines

def kk_pos(g):
    p = nx.kamada_kawai_layout(nxg(g)); return torch.tensor(np.array([p[i] for i in range(g.num_nodes)]))


def load_core():
    cfg = types.SimpleNamespace(**json.load(open(EXT / "CoRe-GD/configs/config_rome.json")))
    cfg.use_cupy = False
    model = get_model(cfg)
    path = Path("runs/core_big.pt")
    model.load_state_dict(torch.load(path if path.exists() else EXT / "CoRe-GD/checkpoints/core_rome.pt", map_location="cpu"))
    model.eval().to(dev)

    def core_pos(g):
        d = Data(x=torch.ones(g.num_nodes, 1), edge_index=to_undirected(g.edge_index, num_nodes=g.num_nodes))
        b = pyg.data.Batch.from_data_list([core_prep.preprocess_dataset([d], cfg)[0]]).to(dev)
        with torch.no_grad():
            return model(b, 20).cpu()  # 20 iterations, as in their evaluation script
    return core_pos


def pivot_mds(G, k=10):
    """PivotMDS (Brandes and Pich 2006), the initialization of DeepGD."""
    n = G.number_of_nodes(); D = np.array(nx.floyd_warshall_numpy(G, nodelist=range(n)))
    k = min(k, n); piv = [0]
    while len(piv) < k:
        piv.append(int(np.argmax(D[:, piv].min(1))))
    C = D[:, piv] ** 2
    C = -0.5 * (C - C.mean(0, keepdims=True) - C.mean(1, keepdims=True) + C.mean())
    U, s, _ = np.linalg.svd(C, full_matrices=False); return U[:, :2] * s[:2]


def load_deepgd():
    model = deepgd.DeepGD()
    path = Path("runs/deepgd_big.pt")
    model.load_state_dict(torch.load(path if path.exists() else EXT / "CoRe-GD/deepgd_checkpoints/rome.pt", map_location="cpu"))
    model.eval().to(dev)

    def deepgd_pos(g):
        G = nxg(g); n = g.num_nodes
        apsp = dict(nx.all_pairs_shortest_path_length(G))
        full, dd = zip(*[((u, v), d) for u in apsp for v, d in apsp[u].items()])
        fe, d = pyg.utils.remove_self_loops(*to_undirected(torch.tensor(full).T, torch.tensor(dd)))
        d = d.float(); init = torch.tensor(pivot_mds(G), dtype=torch.float)
        data = Data(x=init, init_pos=init, edge_index=fe, edge_attr=torch.stack([d, 1 / d ** 2], -1), full_edge_index=fe, d=d,
                    edge_weight=torch.ones(fe.shape[1]), raw_edge_index=to_undirected(g.edge_index, num_nodes=n), n=n)
        with torch.no_grad():
            return model(pyg.data.Batch.from_data_list([data]).to(dev)).cpu()
    return deepgd_pos


def fling_pos(g, cls):
    return torch.tensor(cls(n_components=2, seed=0).fit_transform(nxg(g)))


def baselines(kk=True):
    """name -> function graph -> raw coordinates (to fit into a screen)."""
    out = {"Kamada-Kawai": kk_pos} if kk else {}
    return {**out, "DeepGD": load_deepgd(), "CoRe-GD": load_core(),
            "Fling (stress)": lambda g: fling_pos(g, FlingStress), "Fling (croisements)": lambda g: fling_pos(g, FlingVis)}


def ours(model, g, W, H):
    """Our model (on the CPU), preprocessing included: features from the bare graph."""
    h = graph_input(nxg(g), g.name, pe_dim=g.pe_dim, distances=False)
    return draw(model, h, ROUNDS, W, H).positions


# ---------------------------------------------------------------------------------------------- measures

def crossings(P, g):
    """Pairs of edges that cross (edges sharing a node skipped)."""
    e = g.edge_index.t(); a, b = P[e[:, 0]], P[e[:, 1]]
    def orient(p, q, r): return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    A1, B1 = a[:, None], b[:, None]; A2, B2 = a[None], b[None]
    cross = (orient(A1, B1, A2) * orient(A1, B1, B2) < 0) & (orient(A2, B2, A1) * orient(A2, B2, B1) < 0)
    sh = (e[:, None, 0] == e[None, :, 0]) | (e[:, None, 0] == e[None, :, 1]) | (e[:, None, 1] == e[None, :, 0]) | (e[:, None, 1] == e[None, :, 1])
    return int((cross & ~sh).triu(1).sum())


def overlaps(P):
    """Share of node pairs whose disks overlap."""
    D = torch.cdist(P, P); n = len(P); return float(((D < 2 * R).sum() - n) / (n * (n - 1)))


def edges_on_nodes(P, g, reach=R + 0.5):
    """(edge, node) pairs where the edge passes over a node it does not touch."""
    u, v = g.edge_index
    a, b = P[u], P[v]; ab = b - a
    t = (((P[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
    d = (a[None] + t[..., None] * ab[None] - P[:, None]).norm(dim=-1)
    n = torch.arange(P.shape[0])[:, None]
    return int(((d < reach) & (u[None] != n) & (v[None] != n)).sum())


def stress(P, g):
    """Normalized stress after the best uniform scaling, divided by the number of pairs."""
    i, j = g.dist_index; d = g.dist_value; e = (P[i] - P[j]).norm(dim=1)
    w = d ** -2; s = (w * e * d).sum() / (w * e * e).sum()
    return float((w * (s * e - d) ** 2).sum() / len(d))


NAMES = ["croisements", "nœuds superposés (%)", "arêtes sur un nœud", "écran utilisé (%)", "stress"] + list(MEASURES)


def measures(P, g, W, H):
    P = P.float().cpu()
    span = P.max(0).values - P.min(0).values
    screen = [crossings(P, g), 100 * overlaps(P), edges_on_nodes(P, g), 100 * float(span[0] * span[1]) / (W * H), stress(P, g)]
    return screen + [f(P.double(), g.cpu()) for f, _ in MEASURES.values()]


def evaluate(models, graphs, screens, raw):
    """Mean of each measure per method and screen; our models are averaged."""
    res = {k: {f"{W}x{H}": [] for W, H in screens} for k in ["Notre modèle", *raw]}
    for n, g in enumerate(graphs):
        base = {k: f(g) for k, f in raw.items()}
        for W, H in screens:
            key = f"{W}x{H}"
            res["Notre modèle"][key].append(list(np.mean([measures(ours(m, g, W, H), g, W, H) for m in models], axis=0)))
            for k, P in base.items():
                res[k][key].append(measures(fit(P, W, H), g, W, H))
        if n % 100 == 0:
            print(n, flush=True)
    return {k: {key: list(np.mean(v, axis=0)) for key, v in per.items()} for k, per in res.items()}


def report(summary, screens, name):
    """Writes OUT/name.json and OUT/name.md: the mean over the screens, then each screen."""
    OUT.mkdir(exist_ok=True)
    json.dump({"names": NAMES, "screens": [f"{W}x{H}" for W, H in screens], "summary": summary},
              open(OUT / f"{name}.json", "w"), indent=1)
    lines = ["| méthode | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    for k, per in summary.items():
        lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in np.mean(list(per.values()), axis=0)) + " |")
    for W, H in screens:
        key = f"{W}x{H}"
        lines += ["", key, "| méthode | " + " | ".join(NAMES[:4]) + " |", "|---|---|---|---|---|"]
        for k, per in summary.items():
            lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in per[key][:4]) + " |")
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python benchmark/compare.py CHECKPOINT [CHECKPOINT ...]")
    models = [load_model(Path(p)) for p in sys.argv[1:]]  # on the CPU: one small graph at a time
    data = HERE.parent / "data" / "rome"
    gs = load_dataset(data)
    graphs = [gs[p.stem] for p in split_dataset(data)[2]]  # test split, shared with CoRe-GD and DeepGD
    report(evaluate(models, graphs, SCREENS, baselines()), SCREENS, "compare")
